"""
Hibrit insan dedektoru - YOLO / derin ogrenme YOK.

Neden hibrit?
  - MOG2 (arka plan cikarma) HIZLIDIR ama "insan" bilmez, sadece HAREKET bulur.
    Golge, isik degisimi, sallanan perde de hareket eder. Kisi durunca kaybolur.
  - HOG+SVM "insan" BILIR ama tum kareyi taramak yavastir.

Cozum: MOG2 aday uretir (nerede bakayim?), HOG sadece o adaylari dogrular (bu insan mi?).
Ek olarak periyodik tam-kare HOG taramasi, hic hareket etmeyen kisileri de yakalar.

Akis:
    frame
      |-- MOG2 -> maske -> golge at -> morfoloji -> kontur -> aday kutular
      |                                              |
      |                                     merge_fragments (parcalari birlestir)
      |                                              |
      |                                     boyut/oran filtresi
      |                                              |
      |-- HOG dogrulama (sadece adaylarda)  ---------+
      |-- HOG tam kare tarama (her N frame'de bir)
      |-- MSER (opsiyonel, m tusu)
      |
      +--> nms_merge -> tek kutu listesi
"""

import cv2
import numpy as np

import edges
from boxes import (iou, iou_matrix, merge_fragments, nms_merge, clip_box,
                   split_wide_blob, xywh_to_xyxy, box_area)


def _require_hog():
    """
    HOGDescriptor OpenCV 5.0 ile ana isim alanindan KALDIRILDI (alt modullerde de
    yok). OpenCV 5 klasik dedektorleri birakip DNN tabanlilara yoneldi.

    Bu proje bilincli olarak derin ogrenme kullanmadigi icin OpenCV 4.x gerekir.
    Ciplak AttributeError yerine ne yapilmasi gerektigini soyleyelim.
    """
    if hasattr(cv2, "HOGDescriptor"):
        return

    raise RuntimeError(
        "\n\n"
        "  Bu OpenCV surumunde HOGDescriptor YOK.\n"
        f"  Bulunan surum : {cv2.__version__}\n"
        f"  cv2 konumu    : {getattr(cv2, '__file__', '?')}\n\n"
        "  HOGDescriptor OpenCV 5.0'da kaldirildi. Bu proje klasik (derin ogrenmesiz)\n"
        "  insan tespiti yaptigi icin OpenCV 4.x gerektirir.\n\n"
        "  Cozum 1 - sanal ortamdan cik, sistem Python'unu kullan:\n"
        "      deactivate\n"
        "      python selftest.py\n\n"
        "  Cozum 2 - bu proje icin ayri bir ortam kur:\n"
        "      python -m venv .venv\n"
        "      .venv\\Scripts\\activate\n"
        "      pip install \"opencv-contrib-python<5\" numpy scipy\n\n"
        "  Cozum 3 - HOG olmadan, sadece hareket tabanli calistir (daha az isabetli):\n"
        "      python main.py --no-hog\n"
    )


class Detection:
    """Tek bir tespit: kutu + guven skoru + hangi yontemden geldigi."""
    __slots__ = ("box", "score", "source")

    def __init__(self, box, score, source):
        self.box = tuple(float(v) for v in box)
        self.score = float(score)
        self.source = source  # hog | hog_full | motion | mser

    def __repr__(self):
        return f"Det({self.source}, {self.score:.2f}, {tuple(int(v) for v in self.box)})"


class HybridDetector:
    def __init__(self, cfg, enable_hog=True):
        self.cfg = cfg

        # --- Arka plan modeli -------------------------------------------------
        # history      : kac frame'lik gecmisten arka plan ogrenilsin
        # varThreshold : piksel arka plandan ne kadar sapinca "on plan" sayilsin
        # detectShadows: golgeleri 127 gri degeriyle isaretle (biz onlari atacagiz)
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=cfg.BG_HISTORY,
            varThreshold=cfg.BG_VAR_THRESHOLD,
            detectShadows=True,
        )
        self.bg.setShadowThreshold(cfg.BG_SHADOW_THRESHOLD)
        self.bg.setBackgroundRatio(cfg.BG_BACKGROUND_RATIO)

        # --- HOG + SVM insan dedektoru ---------------------------------------
        # Dalal & Triggs 2005. OpenCV icinde EGITILMIS SVM agirliklari hazir gelir.
        # enable_hog=False ise HOG hic kurulmaz -> OpenCV 5'te de calisir
        # (ama sadece hareket tabanli, cok daha az isabetli).
        self.hog = None
        if enable_hog:
            _require_hog()
            self.hog = cv2.HOGDescriptor()
            self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

        # --- MSER (opsiyonel aday kaynagi) -----------------------------------
        self.mser = cv2.MSER_create()
        self.mser.setDelta(6)
        self.mser.setMinArea(cfg.MIN_AREA // 2)
        self.mser.setMaxArea(cfg.MAX_AREA)

        # --- Morfoloji cekirdekleri ------------------------------------------
        # k_noise : kucuk yuvarlak -> nokta gurultusunu siler (OPEN)
        # k_join  : INCE ve UZUN dikey -> bas/govde/bacak parcalarini birlestirir,
        #           ama YAN YANA duran iki ayri insani BIRLESTIRMEZ (genisligi 3 px)
        self.k_noise = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.k_join = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 17))

        self.frame_idx = 0
        self.use_mser = False
        # Ara adim goruntuleri; views.py ayri pencerelerde gosterir
        self.stages = {}
        self.use_hog = self.hog is not None

        # HOG'un ILK cagrisi ic tamponlari tahsis ettigi icin ~190 ms surer.
        # Bunu burada, kamera acilmadan once harcayalim; yoksa kullanici ilk
        # karede gorunur bir takilma yasar.
        # Isitma, gercek taramayla AYNI boyut ve parametrelerle yapilmali;
        # kucuk bir goruntuyle isitmak ayni ic tamponlari tahsis etmez.
        # Sifir matrisle isitmak YETMEZ: duz goruntude gradyan olmadigi icin HOG
        # gercek hesap yolunu ve paralel is parcacigi havuzunu hic calistirmaz.
        # Gurultulu goruntu, gercek kare ile ayni kod yolunu tetikler.
        if self.hog is not None:
            rng = np.random.default_rng(0)
            warm_full = rng.integers(0, 255,
                                     (int(cfg.HOG_FULL_WIDTH * 0.75), cfg.HOG_FULL_WIDTH, 3),
                                     dtype=np.uint8)
            self.hog.detectMultiScale(warm_full, winStride=(8, 8), padding=(8, 8), scale=1.07)

            warm_roi = rng.integers(0, 255, (cfg.HOG_ROI_HEIGHT, 128, 3), dtype=np.uint8)
            self.hog.detectMultiScale(warm_roi, winStride=(4, 4), padding=(8, 8), scale=1.05)

    def reset_background(self):
        """
        Arka plan modelini sifirdan kur.

        Program baslarken kadrajda olan kisiler modele islenir; yerlerinden
        ayrildiklarinda geride kalici "hayalet" on plan blobu birakirlar.
        Kadraji bosaltip bunu cagirmak modeli temiz sahneyle yeniden ogretir.
        """
        cfg = self.cfg
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=cfg.BG_HISTORY,
            varThreshold=cfg.BG_VAR_THRESHOLD,
            detectShadows=True,
        )
        self.bg.setShadowThreshold(cfg.BG_SHADOW_THRESHOLD)
        self.bg.setBackgroundRatio(cfg.BG_BACKGROUND_RATIO)
        self.frame_idx = 0      # isinma yeniden calissin

    # ------------------------------------------------------------------ MOG2
    def motion_mask(self, frame):
        """
        MOG2 + morfoloji -> temiz ikili on plan maskesi.

        Her ara adim self.stages'e yazilir; views.py bunlari ayri pencerelerde
        gosterir. Hata ayiklarken "nerede bozuldu?" sorusunun cevabi buradadir.
        """
        # Iki fazli ogrenme hizi:
        #   Isinma sirasinda -1 (otomatik, HIZLI) -> arka plan modeli cabuk otursun.
        #   Sonrasinda sabit ve KUCUK -> hareketsiz duran kisi arka plana karismasin.
        # Tek basina kucuk deger kullanmak HATALIDIR: baslangicta sahnede olan
        # kisiler modele islenir ve yerlerinden ayrilinca geride "hayalet" blob
        # birakirlar; yavas ogrenme o hayaleti silemez, sahte ID uretir.
        lr = -1 if self.frame_idx <= self.cfg.WARMUP_FRAMES else self.cfg.BG_LEARNING_RATE
        raw = self.bg.apply(frame, learningRate=lr)

        # Golge pikselleri 127 olarak isaretlenir; 200 esigi ile sadece
        # KESIN on plan (255) hayatta kalir. Golge "insan" sayilmaz.
        _, binary = cv2.threshold(raw, 200, 255, cv2.THRESH_BINARY)

        mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, self.k_noise, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k_join, iterations=2)
        mask = cv2.dilate(mask, self.k_noise, iterations=1)

        # Delik doldurma: dis konturlari ICI DOLU olarak yeniden ciz.
        # Govdenin ortasi maskede bos kalmissa (duz renk, dusuk kontrast)
        # burada kapanir ve siluet gercek bir govde seklini alir.
        if self.cfg.FILL_HOLES:
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(mask, cnts, -1, 255, cv2.FILLED)

        self.stages["raw"] = raw
        self.stages["binary"] = binary
        self.stages["morph"] = mask
        return mask

    def _edge_score(self, base, box, emap):
        """
        Sabit skoru kenar kanitiyla harmanlar.

        base : yontemin kendi taban skoru (eskiden tek basina kullaniliyordu)
        emap : kare basina bir kez hesaplanan Frei-Chen haritasi

        kanit = kutu icindeki ortalama kenar enerjisi / EDGE_REF, 0..1'e kirpilir
        skor  = base + w * kanit * (1 - base)

        DIKKAT - kanit YUKSELTIR, ASLA DUSURMEZ.
        Ilk surum "base*(1-w) + kanit*w" idi ve kanit sifirken skoru tabanin
        ALTINA indiriyordu. Bu, dokusuz nesneleri elettiriyordu: selftest'in
        duz dolgulu dikdortgen "insan"lari MIN_SCORE'un altina dusup HIC
        tespit edilmedi (0 ID). Gercek hayatta da duz renk mont giymis birini
        duz bir duvarin onunde cezalandirirdi.

        Simdiki bicimde kanit=0 iken skor tam olarak eski sabit degerdir -
        yani hicbir sey kaybedilmez - kanit arttikca skor yukselir.
        Yanlis pozitifleri ELEMEK isteyen EDGE_MIN'i acar (bkz. main.py).
        """
        if emap is None or not self.cfg.EDGE_SCORE:
            return base
        e = edges.box_mean(emap, box)
        kanit = min(1.0, e / max(self.cfg.EDGE_REF, 1e-6))
        w = self.cfg.EDGE_WEIGHT
        return base + w * kanit * (1.0 - base)

    def motion_candidates(self, mask):
        """Maskeden aday kutular. Once parcalari birlestir, sonra filtrele."""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        raw_boxes = []
        for c in contours:
            if cv2.contourArea(c) < self.cfg.MIN_AREA * 0.35:
                continue  # cok kucuk parcalari daha birlestirmeden at
            raw_boxes.append(xywh_to_xyxy(cv2.boundingRect(c)))

        boxes = merge_fragments(
            raw_boxes,
            max_y_gap=self.cfg.FRAG_MAX_Y_GAP,
            min_x_overlap=self.cfg.FRAG_MIN_X_OVERLAP,
            y_gap_ratio=self.cfg.FRAG_Y_GAP_RATIO,
        )

        # Yan yana duran kisiler tek bloba birlesmis olabilir; cok genis
        # kutulari dikey izdusum vadilerinden ayir.
        if self.cfg.SPLIT_WIDE_BLOBS:
            split = []
            for b in boxes:
                split.extend(split_wide_blob(mask, b,
                                             person_aspect=self.cfg.PERSON_ASPECT))
            boxes = split

        out = []
        for b in boxes:
            w, h = b[2] - b[0], b[3] - b[1]
            area = w * h
            if area < self.cfg.MIN_AREA or area > self.cfg.MAX_AREA:
                continue
            if h < self.cfg.MIN_HEIGHT:
                continue
            ar = w / max(h, 1e-6)
            if not (self.cfg.MIN_ASPECT <= ar <= self.cfg.MAX_ASPECT):
                continue  # insan dikeydir: w/h kabaca 0.20 - 0.85
            out.append(b)
        return out

    # ------------------------------------------------------------------- HOG
    @staticmethod
    def _shrink_hog_box(x, y, w, h):
        """
        HOG'un dondurdugu kutu, 64x128 pencere + padding yuzunden gercek
        kisiden yaklasik %15 daha genistir. Standart duzeltme.
        """
        return (x + 0.15 * w, y + 0.07 * h, x + 0.85 * w, y + 0.97 * h)

    def hog_verify(self, frame, box):
        """
        Tek bir aday kutuyu HOG+SVM ile dogrula.
        Donen: (duzeltilmis_kutu, skor) veya None (insan degil).
        """
        H, W = frame.shape[:2]
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1

        # Adayi genislet: HOG'un insanin etrafinda baglam gormeye ihtiyaci var.
        # AMA payi mutlak bir tavanla sinirla: buyuk bir adayda %40 pay, ROI'yi
        # neredeyse tum kareye yayar ve HOG arka planda hayali insanlar bulur.
        px = min(bw * 0.40, self.cfg.HOG_PAD_MAX)
        py = min(bh * 0.20, self.cfg.HOG_PAD_MAX)
        rx1, ry1, rx2, ry2 = clip_box((x1 - px, y1 - py, x2 + px, y2 + py), W, H)
        roi = frame[ry1:ry2, rx1:rx2]
        if roi.shape[0] < 96 or roi.shape[1] < 48:
            return None

        # ROI'yi sabit yukseklige olcekle -> HOG'un tarayacagi olcek sayisi azalir (hiz)
        scale = self.cfg.HOG_ROI_HEIGHT / roi.shape[0]
        roi_r = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        if roi_r.shape[0] < 128 or roi_r.shape[1] < 64:
            return None

        rects, weights = self.hog.detectMultiScale(
            roi_r,
            winStride=(4, 4),
            padding=(8, 8),
            scale=1.05,
            hitThreshold=self.cfg.HOG_HIT_THRESHOLD,
        )
        if len(rects) == 0:
            return None

        best = int(np.argmax(weights))
        rx, ry, rw, rh = rects[best]
        hx1, hy1, hx2, hy2 = self._shrink_hog_box(rx, ry, rw, rh)

        # ROI koordinatlarindan tam kare koordinatlarina geri don
        final = clip_box((rx1 + hx1 / scale, ry1 + hy1 / scale,
                          rx1 + hx2 / scale, ry1 + hy2 / scale), W, H)

        # KRITIK: bulunan kutu ADAYLA ortusmeli.
        #
        # Bu fonksiyonun isi "su aday insan mi?" sorusunu yanitlamak. Genisletilmis
        # ROI'nin baska bir kosesinde bulunan bir insan bu soruyu YANITLAMAZ - ama
        # skoru yuksek geldigi icin NMS onu tercih eder ve track gercek kisiden
        # kopup arka plandaki hayalete yapisir. Sonra HOG tetiklemeyi kesince
        # gercek konumda YENI bir ID acilir: tek kisi iki ID alir.
        #
        # Ortusme sarti bunu keser: uyusmuyorsa "dogrulanmadi" de, hareket
        # tespiti kendi yerinde kalsin.
        if iou(final, box) < self.cfg.HOG_VERIFY_MIN_IOU:
            return None

        # SVM agirligi genelde 0..2 arasi; 0.55..0.98 skoruna esle
        conf = 0.55 + min(float(weights[best]), 2.0) * 0.215
        return final, conf

    def hog_full_frame(self, frame):
        """
        Tam kare HOG taramasi. Pahali oldugu icin her N frame'de bir calisir.
        Amaci: HIC HAREKET ETMEYEN kisileri yakalamak (MOG2 onlari goremez).
        """
        H, W = frame.shape[:2]
        scale = self.cfg.HOG_FULL_WIDTH / float(W)
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)

        rects, weights = self.hog.detectMultiScale(
            small,
            winStride=(8, 8),
            padding=(8, 8),
            scale=1.07,
            hitThreshold=self.cfg.HOG_HIT_THRESHOLD,
        )

        dets = []
        for (x, y, w, h), wt in zip(rects, weights):
            bx = self._shrink_hog_box(x, y, w, h)
            box = clip_box((bx[0] / scale, bx[1] / scale, bx[2] / scale, bx[3] / scale), W, H)
            if box_area(box) < self.cfg.MIN_AREA:
                continue
            conf = 0.55 + min(float(wt), 2.0) * 0.215
            dets.append(Detection(box, conf, "hog_full"))
        return dets

    # ------------------------------------------------------------------ MSER
    def mser_candidates(self, gray):
        """
        MSER: esik degerini KENDI secen bolge bulucu. Aydinlatmadan bagimsiz,
        kararli bolgeler dondurur. Burada ek aday kaynagi olarak kullaniliyor.
        """
        _, bboxes = self.mser.detectRegions(gray)
        out = []
        for (x, y, w, h) in bboxes:
            if h < self.cfg.MIN_HEIGHT or w * h < self.cfg.MIN_AREA:
                continue
            ar = w / max(float(h), 1e-6)
            if not (self.cfg.MIN_ASPECT <= ar <= self.cfg.MAX_ASPECT):
                continue
            out.append((float(x), float(y), float(x + w), float(y + h)))
        return merge_fragments(out, max_y_gap=10, min_x_overlap=0.6)

    # ----------------------------------------------------------------- detect
    def detect(self, frame, trusted_boxes=None):
        """
        Ana giris noktasi.

        trusted_boxes: tracker'in ONAYLADIGI mevcut kutular. Bir aday bunlardan
        biriyle ortusuyorsa HOG dogrulamasi ATLANIR -> hem hizli, hem de kisi
        durup HOG'u kaybettiginde ID dusmez. (Takip, dedektore geri besleme yapar.)

        Donen: (detections, debug_mask)
        """
        self.frame_idx += 1
        self.stages = {}
        cfg = self.cfg
        H, W = frame.shape[:2]

        mask = self.motion_mask(frame)

        # Arka plan modeli isinana kadar tespit uretme (ilk karelerde her sey hareket)
        if self.frame_idx <= cfg.WARMUP_FRAMES:
            self.stages["candidates"] = []
            self.stages["detections"] = []
            return [], mask

        # Kenar kanitini dogrudan MASKEYE uygula (EDGE_MASK > 0 ise).
        # Aday uretiminden ONCE yapilir ki hem maske hem adaylar temizlensin:
        # ic dokusu olmayan lekeler (golge, MOG2 hayaleti) tamamen silinir.
        if getattr(cfg, "EDGE_MASK", 0.0) > 0:
            mask = edges.mask_filtresi(
                frame, mask, cfg.EDGE_MASK,
                scale=getattr(cfg, "EDGE_SCALE", 0.5),
                min_alan=getattr(cfg, "EDGE_MASK_MIN_AREA", 900))
            self.stages["kenar suzulmus maske"] = mask

        candidates = self.motion_candidates(mask)
        self.stages["candidates"] = candidates
        trusted = list(trusted_boxes or [])

        # Frei-Chen haritasi kare basina BIR KEZ. Aday basina hesaplamak
        # aday sayisiyla dogru orantili maliyet demekti; bu sabit ~3 ms.
        emap = None
        if cfg.EDGE_SCORE and len(candidates):
            emap = (edges.sobel(frame)
                    if getattr(cfg, "EDGE_METHOD", "frei_chen") == "sobel"
                    else edges.frei_chen(frame,
                                         scale=getattr(cfg, "EDGE_SCALE", 1.0)))
            self.stages["kenar (Frei-Chen)"] = (emap * 255).astype(np.uint8)

        dets = []

        # --- 1) Hareket adaylarini dogrula -----------------------------------
        if len(candidates):
            if trusted:
                ov = iou_matrix(candidates, trusted).max(axis=1)
            else:
                ov = np.zeros(len(candidates), dtype=np.float32)

            for cand, o in zip(candidates, ov):
                # EDGE_MIN acilmissa kenar kaniti hic olmayan adaylari at
                if emap is not None and cfg.EDGE_MIN > 0:
                    if edges.box_mean(emap, cand) < cfg.EDGE_MIN:
                        continue

                if o >= cfg.TRUST_IOU:
                    # Zaten takip edilen bir kisi -> HOG'a gerek yok
                    dets.append(Detection(cand,
                                          self._edge_score(0.62, cand, emap), "motion"))
                    continue

                if not self.use_hog:
                    dets.append(Detection(cand, self._edge_score(0.40, cand, emap), "motion"))
                    continue

                res = self.hog_verify(frame, cand)
                if res is not None:
                    dets.append(Detection(res[0], res[1], "hog"))
                elif cfg.KEEP_UNVERIFIED_MOTION:
                    # HOG hayir dedi ama tamamen atmayalim: dusuk skorla tut.
                    # Tracker MIN_HITS kurali ile bunlari zaten eleyecek.
                    dets.append(Detection(
                        cand, self._edge_score(cfg.MOTION_ONLY_SCORE, cand, emap), "motion"))

        # --- 2) Periyodik tam kare taramasi (duran kisiler icin) -------------
        if self.use_hog and cfg.HOG_FULL_EVERY > 0 and self.frame_idx % cfg.HOG_FULL_EVERY == 0:
            dets.extend(self.hog_full_frame(frame))

        # --- 3) MSER (opsiyonel) ---------------------------------------------
        if self.use_mser:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for b in self.mser_candidates(gray):
                dets.append(Detection(b, 0.30, "mser"))

        # --- 4) Tek kutuya indirge -------------------------------------------
        if len(dets) > 1:
            merged_boxes, merged_scores = nms_merge(
                [d.box for d in dets], [d.score for d in dets], iou_thr=cfg.NMS_IOU
            )
            src_lookup = sorted(dets, key=lambda d: -d.score)
            final = []
            for b, s in zip(merged_boxes, merged_scores):
                source = next((d.source for d in src_lookup if abs(d.score - s) < 1e-6), "motion")
                final.append(Detection(clip_box(b, W, H), s, source))
            dets = final

        dets = [d for d in dets if d.score >= cfg.MIN_SCORE and box_area(d.box) >= cfg.MIN_AREA]
        self.stages["detections"] = dets
        return dets, mask
