"""
Coklu nesne takibi (multi-object tracking) + kalici renk atama.

Eski koddaki sorun: sadece merkez (centroid) mesafesine bakiyordu. Iki kisi
yaklasinca ID'ler yer degistiriyordu, kisi bir kare kaybolunca ID ucuyordu.

Buradaki cozum uc katmanli bir maliyet fonksiyonu:

    maliyet = W_IOU  * (1 - IoU(tahmin_kutu, tespit_kutu))     <- sekil + konum
            + W_DIST * (merkez_mesafesi / esik)                 <- konum
            + W_HIST * gorunus_mesafesi                        <- GORUNUS (kim bu?)

Bu cost matrix Hungarian algoritmasi (linear_sum_assignment) ile
GLOBAL OPTIMAL eslestirilir. Greedy eslestirme yerel hata yapar, bu yapmaz.

Ekstra kararlilik mekanizmalari:
  - Hiz tahmini    : kutu bir sonraki karede nerede olacak? (IoU'yu ayakta tutar)
  - EMA yumusatma  : kutu kare kare titremez
  - MIN_HITS       : bir tespit N kare ust uste gorulmeden CIZILMEZ (false positive filtresi)
  - Re-ID bankasi  : kaybolan ID bir sure hafizada tutulur; kisi geri gelince
                     appearance signature'dan tanip AYNI ID + AYNI RENGI geri alir
                     (imza = ust/alt giysi histogramlari, bkz. appearance.py)
"""

import colorsys
import random

import cv2
import numpy as np

# Hungarian algoritmasi: scipy varsa onun (C ile yazilmis, hizli) surumunu kullan,
# yoksa assignment.py icindeki saf numpy surumune dus. Ikisi ayni sonucu verir
# (500 rastgele matriste dogrulandi), sadece hiz farki vardir.
try:
    from scipy.optimize import linear_sum_assignment
except ImportError:  # scipy kurulu degil
    from assignment import linear_sum_assignment

import appearance
from boxes import iou_matrix, box_center

BIG = 1e6  # "bu eslestirme yasak" maliyeti


# --------------------------------------------------------------------- renk
class ColorBook:
    """
    Rastgele ama BIRBIRINDEN AYIRT EDILEBILIR renkler uretir.

    Saf random BGR bazen iki koyu lacivert uretir ve kutular birbirine karisir.
    Bunun yerine HSV'de rastgele bir TON (hue) secilir; doygunluk ve parlaklik
    yuksek sabitlenir. Yeni ton, kullanimdaki tonlardan en az MIN_HUE_GAP uzak
    olmaya zorlanir -> her ID gozle net ayrilir.
    """

    MIN_HUE_GAP = 0.11  # 0..1 arasi ton mesafesi (~40 derece)

    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.used_hues = []

    def _hue_ok(self, h):
        for u in self.used_hues:
            d = abs(h - u)
            d = min(d, 1.0 - d)  # ton dairesel: 0.98 ile 0.02 komsudur
            if d < self.MIN_HUE_GAP:
                return False
        return True

    def new_color(self):
        h = self.rng.random()
        for _ in range(60):  # uygun ton bulmaya calis, bulamazsa sonuncuyu kabul et
            if self._hue_ok(h):
                break
            h = self.rng.random()

        self.used_hues.append(h)
        if len(self.used_hues) > 24:
            self.used_hues.pop(0)

        s = self.rng.uniform(0.75, 1.00)
        v = self.rng.uniform(0.85, 1.00)
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        return (int(b * 255), int(g * 255), int(r * 255))  # OpenCV BGR ister


# ---------------------------------------------------------------- gorunus
# Appearance signature artik appearance.py'de: kisinin kutusu MSER ile ust/alt giysi
# olarak bolutlenir ve her parca icin ayri LAB histogrami tutulur.
# Boylece "ayni tisort, farkli pantolon" iki kisi ayirt edilebilir ve kutunun
# icindeki arka plan pikselleri imzaya karismaz.


# ----------------------------------------------------------------- Track
class Track:
    def __init__(self, track_id, box, color, appear, cfg):
        self.id = track_id
        self.cfg = cfg
        self.box = np.array(box, dtype=np.float32)
        self.color = color
        self.appearance = appear

        self.velocity = np.zeros(2, dtype=np.float32)
        self.hits = 1          # kac kez tespitle eslesti
        self.age = 1           # kac karedir yasiyor
        self.lost = 0          # kac karedir eslesemiyor
        self.confirmed = False
        self.trail = [box_center(box)]
        self.last_source = "new"

    # ------------------------------------------------------------ tahmin
    def predict_box(self):
        """Sabit hiz varsayimiyla kutunun bir sonraki karedeki yeri."""
        vx, vy = self.velocity
        return (float(self.box[0] + vx), float(self.box[1] + vy),
                float(self.box[2] + vx), float(self.box[3] + vy))

    # ------------------------------------------------------------ guncelle
    def update(self, box, frame, source="motion", mser=None):
        new = np.array(box, dtype=np.float32)

        old_c = np.array(box_center(self.box), dtype=np.float32)
        new_c = np.array(box_center(new), dtype=np.float32)

        # Hiz: ani sicramalari yutmak icin ustel hareketli ortalama
        a = self.cfg.VELOCITY_ALPHA
        self.velocity = a * (new_c - old_c) + (1 - a) * self.velocity

        # Kutu yumusatma
        if getattr(self.cfg, "BOX_STABLE", False):
            self.box = self._kararli_kutu(new)
        else:
            b = self.cfg.BOX_ALPHA
            self.box = b * new + (1 - b) * self.box

        # Appearance signature'i YAVAS guncelle. Hizli guncellersen kisi bir arka
        # planin onunden gecerken imza kayar ve re-id bozulur.
        if mser is not None:
            new_appear = appearance.compute(frame, self.box, mser, self.cfg)
            if not new_appear.is_empty():
                self.appearance = appearance.blend(self.appearance, new_appear,
                                                   self.cfg.HIST_ALPHA)

        self.hits += 1
        self.lost = 0
        self.last_source = source
        if self.hits >= self.cfg.MIN_HITS:
            self.confirmed = True

        self.trail.append(box_center(self.box))
        if len(self.trail) > self.cfg.TRAIL_LEN:
            self.trail.pop(0)

    def _kararli_kutu(self, new):
        """
        Kutuyu KONUM ve BOYUT olarak ayirip ayri hizlarda gunceller.

        Tek alfa ile ikisi birlikte guncellenirdi ve maske parcalandiginda
        (bacak kopunca, golge eklenince) kutu boyu zipliyordu. Insanin boyu
        kare kare degismez - sadece yeri degisir. Bu yuzden:

          merkez : hizli takip   (BOX_POS_ALPHA)
          boyut  : agir, olu bolgeli, en/boy sinirli

        Donen: yeni kutu (x1, y1, x2, y2) float32
        """
        cfg = self.cfg
        # mevcut ve yeni kutuyu merkez + boyut olarak coz
        ecx, ecy = (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2
        ew, eh = self.box[2] - self.box[0], self.box[3] - self.box[1]
        ncx, ncy = (new[0] + new[2]) / 2, (new[1] + new[3]) / 2
        nw, nh = new[2] - new[0], new[3] - new[1]

        # --- konum: cevik ---
        pa = cfg.BOX_POS_ALPHA
        cx = pa * ncx + (1 - pa) * ecx
        cy = pa * ncy + (1 - pa) * ecy

        # --- boyut: olu bolge + agir yumusatma ---
        sa = cfg.BOX_SIZE_ALPHA
        dz = cfg.BOX_SIZE_DEADZONE
        w = ew if abs(nw - ew) < ew * dz else sa * nw + (1 - sa) * ew
        h = eh if abs(nh - eh) < eh * dz else sa * nh + (1 - sa) * eh
        w, h = max(w, 4.0), max(h, 8.0)

        # --- en/boy sinirla: insan dikeydir, kutu bodurlasmasin ---
        ar = w / h
        if ar > cfg.BOX_ASPECT_MAX:
            w = h * cfg.BOX_ASPECT_MAX
        elif ar < cfg.BOX_ASPECT_MIN:
            w = h * cfg.BOX_ASPECT_MIN

        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
                        dtype=np.float32)

    def mark_missed(self):
        """Eslesemedi: tahmini konuma kaydir ve kayip sayacini artir."""
        self.lost += 1
        self.box = np.array(self.predict_box(), dtype=np.float32)
        self.velocity *= 0.85  # kayipken hizi sondur, uzaga ucmasin

    def as_tuple(self):
        return tuple(float(v) for v in self.box)


# ---------------------------------------------------------------- Tracker
class Tracker:
    def __init__(self, cfg, seed=None):
        self.cfg = cfg
        self.tracks = []
        self.lost_bank = []   # re-id icin bekleyen olu track'ler
        self.colors = ColorBook(seed)
        self._next_id = 1
        # Kutu ICI bolutleme icin MSER (tum karede degil - orada gurultu uretir)
        self.mser = appearance.make_mser(cfg)

        # OpenCV'nin BGR2LAB donusumu ILK cagrida sRGB gamma arama tablolarini
        # kurar: 140 ms. Sonraki cagrilar 0.05 ms. Bu bedeli burada odemezsek,
        # ilk kisi ekrana girdigi anda gorunur bir donma yasanir.
        # linear_sum_assignment de ilk cagrida ~1 ms derleme/kurulum ister.
        warm = np.zeros((16, 16, 3), np.uint8)
        cv2.cvtColor(warm, cv2.COLOR_BGR2LAB)
        linear_sum_assignment(np.zeros((2, 2), dtype=np.float32))

    # ------------------------------------------------------------- yardimci
    def confirmed_boxes(self):
        """Dedektore geri beslenecek guvenilir kutular."""
        return [t.as_tuple() for t in self.tracks if t.confirmed and t.lost == 0]

    def _spawn(self, box, frame, source):
        appear = appearance.compute(frame, box, self.mser, self.cfg)

        # --- Re-ID: bu yeni tespit, yakinda kaybettigimiz biri olabilir mi? ---
        best, best_d = None, self.cfg.REID_HIST_THRESHOLD
        cx, cy = box_center(box)
        for t in self.lost_bank:
            px, py = box_center(t.predict_box())
            # Isinlanma yok: kaybolus suresiyle orantili bir yaricap icinde olmali
            radius = self.cfg.REID_MAX_DIST * (1 + t.lost / 10.0)
            if (cx - px) ** 2 + (cy - py) ** 2 > radius ** 2:
                continue
            d = appearance.distance(t.appearance, appear, self.cfg)
            if d < best_d:
                best, best_d = t, d

        if best is not None:
            self.lost_bank.remove(best)
            best.box = np.array(box, dtype=np.float32)
            best.lost = 0
            best.confirmed = True           # daha once onaylanmisti, guveni koru
            best.last_source = source + "+reid"
            self.tracks.append(best)
            return best

        # --- Gercekten yeni biri: yeni ID + yeni rastgele renk ---------------
        t = Track(self._next_id, box, self.colors.new_color(), appear, self.cfg)
        t.last_source = source
        self._next_id += 1
        self.tracks.append(t)
        return t

    # ---------------------------------------------------------------- maliyet
    def _cost_matrix(self, dets, frame):
        cfg = self.cfg
        T, D = len(self.tracks), len(dets)
        cost = np.full((T, D), BIG, dtype=np.float32)

        pred = [t.predict_box() for t in self.tracks]
        det_boxes = [d.box for d in dets]
        ious = iou_matrix(pred, det_boxes)

        det_appears = [appearance.compute(frame, b, self.mser, self.cfg)
                       for b in det_boxes]

        for i, t in enumerate(self.tracks):
            pc = np.array(box_center(pred[i]), dtype=np.float32)
            for j, d in enumerate(dets):
                dc = np.array(box_center(d.box), dtype=np.float32)
                dist = float(np.linalg.norm(pc - dc))

                # Kapi (gating): imkansiz eslestirmeleri Hungarian algoritmasina hic sokma
                if ious[i, j] < cfg.IOU_GATE and dist > cfg.DIST_GATE:
                    continue

                hd = appearance.distance(t.appearance, det_appears[j], self.cfg)
                cost[i, j] = (cfg.W_IOU * (1.0 - float(ious[i, j]))
                              + cfg.W_DIST * min(dist / cfg.DIST_GATE, 1.0)
                              + cfg.W_HIST * hd)
        return cost

    # ---------------------------------------------------------------- update
    def update(self, dets, frame):
        cfg = self.cfg

        for t in self.tracks:
            t.age += 1

        # --- 1) Eslestirme ---------------------------------------------------
        matched_d = set()
        if self.tracks and dets:
            cost = self._cost_matrix(dets, frame)
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] >= BIG:
                    continue  # kapidan gecemeyen eslestirme -> gecersiz
                self.tracks[r].update(dets[c].box, frame, dets[c].source, self.mser)
                matched_d.add(c)
            matched_t = {r for r, c in zip(rows, cols) if cost[r, c] < BIG}
        else:
            matched_t = set()

        # --- 2) Eslesemeyen track'ler ----------------------------------------
        for i, t in enumerate(self.tracks):
            if i not in matched_t:
                t.mark_missed()

        # --- 3) Olen track'leri re-id bankasina al ---------------------------
        alive = []
        for t in self.tracks:
            # Henuz onaylanmamis (tentative) bir track TEK bir kare bile
            # eslesemezse aninda silinir. Dedektorun tek karelik false positive'leri
            # boylece asla ID uretemez. (SORT'un klasik kurali.)
            # Bu satir olmazsa, 12 karede bir tesadufen eslesen bir hayalet
            # yavas yavas MIN_HITS'e ulasip "onayli" olur ve ekranda ID sismesi yapar.
            if not t.confirmed and t.lost > 0:
                continue

            if t.lost > cfg.MAX_LOST:
                if t.confirmed:
                    self.lost_bank.append(t)
                continue
            alive.append(t)
        self.tracks = alive

        # Banka temizligi: cok eskiyenleri unut
        for t in self.lost_bank:
            t.lost += 1
        self.lost_bank = [t for t in self.lost_bank if t.lost <= cfg.REID_MAX_AGE]
        if len(self.lost_bank) > cfg.REID_BANK_SIZE:
            self.lost_bank = self.lost_bank[-cfg.REID_BANK_SIZE:]

        # --- 4) Eslesemeyen tespitler -> yeni track (veya re-id) -------------
        for j, d in enumerate(dets):
            if j in matched_d:
                continue
            if d.score < cfg.NEW_TRACK_MIN_SCORE:
                continue  # dusuk guvenli tespitten yeni ID acma
            self._spawn(d.box, frame, d.source)

        return [t for t in self.tracks if t.confirmed and t.lost <= cfg.DRAW_MAX_LOST]
