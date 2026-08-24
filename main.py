"""
Webcam ile KLASIK goruntu isleme tabanli insan tespiti + her kisiye kalici rastgele renk.
YOLO / derin ogrenme kullanilmaz.

Calistirma:
    python main.py                 # webcam 0
    python main.py --source 1      # baska kamera
    python main.py --source v.mp4  # video dosyasi
    python main.py --mode yakin    # masa basi webcam (bas + ust govde)
    python main.py --tune          # esik ayar panelini ac
    python main.py --stages        # tum asama pencerelerini acik baslat
    python main.py --no-hog        # HOG'suz (OpenCV 5 icin)

Tuslar:
    q / ESC : cikis                SPACE : duraklat
    1..6    : asama penceresi ac/kapa     0 : mozaik (hepsi tek pencerede)
    z       : merkez bolgesi ac/kapa      b : siluetin yaninda kutu da ciz
    m       : MSER ac/kapa                h : HOG dogrulama ac/kapa
    r       : tracker sifirla             x : ARKA PLAN modelini sifirla
    n       : duraklatilmisken tek kare
    s       : ekran goruntusu kaydet

Asamalar:
    1 Ham kare      2 MOG2 ham maske   3 Golge atildi
    4 Morfoloji     5 Adaylar + HOG    6 Siluetler
"""

import argparse
import time
from collections import deque

import cv2
import numpy as np

import presets
import views
from detector import HybridDetector
from tracker import Tracker


# ============================================================== AYARLAR
class Config:
    # --- Isleme cozunurlugu -------------------------------------------------
    # Kucuk kare = hizli. Tum esikler BU genislige gore ayarlanmistir.
    PROC_WIDTH = 640

    # --- Arka plan cikarma (MOG2) -------------------------------------------
    BG_HISTORY = 400          # kac kare geriden arka plan ogrenilsin
    BG_VAR_THRESHOLD = 32     # dusurursen daha hassas (ama daha gurultulu)
    WARMUP_FRAMES = 25        # arka plan modeli otursun diye bekleme

    # Ogrenme hizi. -1 = otomatik, AMA otomatik deger erken karelerde
    # 1/(2*kare_sayisi) olur ve cok yuksektir: duz renkli bir govde ~40 karede
    # arka plana ogrenilir, maskede sadece kenari kalir. Sabit ve kucuk bir
    # deger vermek bunu onler. Kucultursen kisi daha uzun sure "on plan" kalir,
    # ama sahnedeki gercek degisimlere (isik, esya) uyum yavaslar.
    # Deger CDnet baseline (gercek, yayinlanmis benchmark) ve sentetik sokak
    # videosunda birlikte taranarak secildi:
    #     lr      CDnet F1   sokak mAP   kararli ID (gercek 5)
    #     0.010     0.759      0.465          6
    #     0.008     0.766      0.477          7     <- secildi
    #     0.006       -        0.493         12     mAP en iyi ama ID sisiyor
    #     0.004     0.783      0.386         24     CDnet sever, takip coker
    #
    # 0.004 CDnet'te en yuksek skoru verir cunku orada olculen sey MASKE
    # kalitesi; hayaletler birkac fazla piksel demektir. Ama takip icin her
    # hayalet AYRI BIR ID demek - 5 kisilik sahnede 24 ID. Bu projenin hedefi
    # "her kisiye kalici renk" oldugu icin ID kararliligi mAP'ten onceliklidir.
    #
    # Sahnende kisiler uzun sure HAREKETSIZ duruyorsa (masa basi, oturan biri)
    # dusurmek recall'u ciddi artirir: CDnet 'office' videosunda kisi masaya
    # oturunca recall 0.89'dan 0.16'ya duser - MOG2 onu arka plana ogrenir.
    BG_LEARNING_RATE = 0.008

    # Golge esigi (0-1). MOG2 bir pikseli, arka planin KARARTILMIS hali gibi
    # gorunuyorsa golge sayar. Varsayilan 0.5 cok genistir: koyu pantolon,
    # koyu sac, siyah mont "golge" damgasi yiyip maskeden silinir.
    # Yukseltmek bandi daraltir -> daha az yanlis golge.
    BG_SHADOW_THRESHOLD = 0.70

    # Bir pikselin "arka plan" sayilmasi icin gereken model agirligi (0-1).
    # Varsayilan 0.9 cok musamahakardir: duz renkli bir govde yavas hareket
    # ederken icini arka plan sayar, maskede sadece kenari kalir (siluet ince
    # bir serit olur). Dusurmek govdenin ICINI de on plana alir.
    #   0.90 -> kutu doluluk %40   0.70 -> %80   0.60 -> %86
    # Cok dusurursen, program basladiginda kadrajda olan kisiler modele islenir
    # ve yerlerinden ayrilinca geride hayalet blob birakir. Boyle bir durumda
    # kadrajdan cik ve 'x' tusuyla arka plan modelini sifirla.
    BG_BACKGROUND_RATIO = 0.70

    # Maskedeki kapali konturlarin ICINI doldur. Insan ici dolu bir cisimdir;
    # govdenin ortasinda delik olmasi fiziksel olarak anlamsizdir.
    FILL_HOLES = True

    # --- Aday kutu filtreleri (640 px genislik icin) ------------------------
    MIN_AREA = 1800           # bundan kucuk kutu = gurultu
    MAX_AREA = 200000
    MIN_HEIGHT = 60           # insan en az bu kadar yuksek gorunmeli
    MIN_ASPECT = 0.15         # w/h alt sinir
    MAX_ASPECT = 0.90         # w/h ust sinir (insan dikeydir)

    # --- Parca birlestirme (bas/govde/bacak tek kutuya) ---------------------
    FRAG_MAX_Y_GAP = 34       # dikey bosluk bu kadara kadar ayni kisi sayilir
    FRAG_MIN_X_OVERLAP = 0.35 # yatayda en az bu oranda ortusmeli
    # Dikey bosluk esigi, kutu yuksekliginin orani olarak da hesaplanir ve
    # yukaridaki sabit deger ile buyuk olani kullanilir. Kamera yakinsa her sey
    # buyur, bas-govde bosluğu da buyur; sabit piksel esigi asilir ve tek kisi
    # iki kutuya bolunur. Oranli esik her mesafede calisir.
    FRAG_Y_GAP_RATIO = 0.28

    # Yan yana duran kisiler tek bloba birlesirse (kalabalik, occlusion) hepsi
    # tek ID alir ve recall coker. Cok genis kutular, maskenin dikey izdusum
    # profilindeki vadilerden ayrilir. PERSON_ASPECT tek bir kisi icin beklenen
    # en/boy oranidir; blob bundan genisse icinde birden fazla kisi var demektir.
    SPLIT_WIDE_BLOBS = True
    PERSON_ASPECT = 0.35

    # --- HOG + SVM -----------------------------------------------------------
    HOG_HIT_THRESHOLD = 0.0   # yukselt -> daha az false positive, daha cok kacan
    HOG_ROI_HEIGHT = 224      # aday ROI bu yukseklige olceklenir (hiz/isabet dengesi)
    HOG_FULL_WIDTH = 400      # tam kare taramasinin cozunurlugu
    HOG_FULL_EVERY = 12       # her N karede bir tam kare tara (0 = kapali)
    # Aday dogrulanirken etrafina eklenen pay (piksel tavani). Buyuk adaylarda
    # oransal pay ROI'yi tum kareye yayar ve HOG arka planda hayali insan bulur.
    HOG_PAD_MAX = 70
    # Dogrulama sonucu kutunun ADAYLA en az bu kadar ortusmesi gerekir.
    # Ortusmuyorsa HOG baska bir seyi bulmustur; aday dogrulanmamis sayilir.
    HOG_VERIFY_MIN_IOU = 0.25

    # --- Skorlar / NMS -------------------------------------------------------
    TRUST_IOU = 0.30          # takip edilen kutuyla bu kadar ortusen adaya HOG sorulmaz
    KEEP_UNVERIFIED_MOTION = True
    MOTION_ONLY_SCORE = 0.32  # HOG onaylamadi ama hareket var
    MIN_SCORE = 0.30
    NMS_IOU = 0.40            # bundan cok ortusenler TEK kutuda birlestirilir

    # --- kenar kaniti (Frei-Chen) ------------------------------------------
    # Hareket adaylarinin skoru eskiden SABIT sayilardi (0.62 / 0.40 / 0.32).
    # Yani NMS siralama yaparken elinde gercek bir guven olcusu yoktu.
    # Frei-Chen kenar enerjisi gercek kanit uretir: gercek nesnenin KENDI siniri
    # ve ic dokusu vardir, golgenin ve MOG2 hayaletinin yoktur.
    #
    # CDnet'te 8 sekansta olculdu (17.8k aday): recall'un %95'i korunurken
    # yanlis pozitiflerin %71'i eleniyor, precision 0.656 -> 0.863.
    # UYARI: termal goruntude TERSINE calisiyor (park sekansi AUC 0.318) -
    # sicak cisim duz bir leke olarak gorunur, kenari yoktur. Termal kullanacaksan
    # EDGE_SCORE = False yap.
    # Kanit YUKSELTIR, asla dusurmez: skor = base + w*kanit*(1-base).
    # Boylece kenar kaniti olmayan aday eski sabit skoruyla ayakta kalir,
    # olan aday one cikar. Hicbir tespit kaybedilmez.
    EDGE_SCORE = True
    EDGE_METHOD = "frei_chen"   # "frei_chen" | "sobel"

    # Kenar haritasi kucultulmus karede hesaplanir. Frei-Chen 9 konvolusyondur
    # ve 640x480'de tam cozunurlukte ~15 ms surer - 30 fps butcesinin yarisi.
    # 0.5'te ~3.5 ms'ye duser (Sobel ile ayni) ve AYRIM KORUNUR:
    # peopleInShade AUC 0.975 -> 0.960 (Sobel ayni sekansta 0.637).
    EDGE_SCALE = 0.5
    EDGE_WEIGHT = 0.45        # kanitin skoru ne kadar yukseltebilecegi (0=kapali)
    EDGE_REF = 0.10           # "tam kanit" sayilan kenar enerjisi
    EDGE_MIN = 0.0            # bunun altindaki adaylari TAMAMEN at (0 = kapali)
                              # olculen iyi deger ~0.068, ama sahneye gore degisir

    # Kenar kanitini dogrudan MASKEYE uygula: ic kenar enerjisi bu esigin
    # altinda kalan lekeler (golge, MOG2 hayaleti) silinir. 0 = KAPALI.
    #
    # DIKKAT - BU ESIK SAHNEYE OZELDIR, GENEL BIR DEGER YOKTUR.
    # Ayni buyuklukteki gercek insanlar icin olculen kenar enerjisi medyani:
    #     sokak.mp4  0.0981
    #     vtest.avi  0.3243      -> 3.3 KAT fark
    # CDnet'te bulunan 0.06 degeri vtest'te hicbir seyi kesmiyor, sokak'ta ise
    # MESRU insanlari kesiyordu (kare basina tespit 2.48 -> 0.99, kaybolanlar
    # uzaktaki kisilerdi). Kameraya bu bayrakla girme; once o sahnede olc.
    # Sabit birakilmasinin sebebi: benchmark'ta veri setine gore ayarlanabilir.
    EDGE_MASK = 0.0
    # Bu alandan kucuk lekelere kenar filtresi UYGULANMAZ. Uzak/kucuk nesnelerde
    # ic dokuyu olcecek piksel kalmadigi icin filtre onlari haksiz yere siliyordu.
    EDGE_MASK_MIN_AREA = 900

    # --- Tracker maliyet agirliklari ----------------------------------------
    W_IOU = 1.00              # sekil + konum ortusmesi
    W_DIST = 0.45             # merkez mesafesi
    W_HIST = 0.85             # LAB gorunus benzerligi  <- ID karismasini onler
    IOU_GATE = 0.10           # bu IoU'nun altinda VE uzaktaysa eslestirme yasak
    DIST_GATE = 110.0         # piksel

    # --- Tracker davranisi ---------------------------------------------------
    MIN_HITS = 3              # bir track cizilmeden once kac kez gorulmeli
    MAX_LOST = 20             # kac kare eslesemezse track olur
    DRAW_MAX_LOST = 6         # kayipken kac kare daha cizilmeye devam etsin
    BOX_ALPHA = 0.55          # kutu yumusatma (dusuk = daha sakin, gec tepkili)

    # --- kutu kararliligi ---------------------------------------------------
    # Tek bir BOX_ALPHA ile kutunun KONUMU ve BOYUTU ayni hizda guncellenirdi.
    # Sorun: kisi yururken konum hizli takip etmeli ama boyutu degismemeli.
    # Maske parcalaninca (bacak kopunca, golge eklenince) kutu boyu ziplardi.
    # Ayri alfalar bunu ayirir: konum cevik, boyut agir.
    BOX_STABLE = True
    BOX_POS_ALPHA = 0.60      # merkez ne kadar hizli takip etsin
    BOX_SIZE_ALPHA = 0.18     # en/boy ne kadar YAVAS degissin (kucuk = sakin)

    # Insan dikeydir. Maske sadece govdeyi yakalayinca kutu bodurlasir; en/boy
    # oranini bu araliga sikistirmak kutunun sekil bozmasini engeller.
    BOX_ASPECT_MIN = 0.22     # w/h alt sinir (cok ince olmasin)
    BOX_ASPECT_MAX = 0.75     # w/h ust sinir (cok bodur olmasin)

    # Boyut sadece bu orandan fazla degisirse guncellenir. Kucuk dalgalanmalar
    # (maske kenarinda 2-3 piksel oynama) tamamen yok sayilir -> kutu nefes almaz.
    BOX_SIZE_DEADZONE = 0.06
    VELOCITY_ALPHA = 0.45
    HIST_ALPHA = 0.06         # appearance signature guncelleme hizi (yavas olmali)
    TRAIL_LEN = 28
    # Yeni ID acmak icin gereken min skor. MOTION_ONLY_SCORE'un ALTINDA olmali,
    # yoksa HOG'un dogrulayamadigi bir kisi (kotu isik, cok yakin, yarim govde)
    # asla ID alamaz. Guvenli, cunku onaylanmamis track ilk iskada siliniyor.
    NEW_TRACK_MIN_SCORE = 0.30

    # --- Appearance signature (appearance.py) -------------------------------------
    # Kisinin kutusu MSER ile ust/alt giysi olarak bolutlenir, her parca icin
    # ayri LAB histogrami tutulur. Tek histogram "ayni tisort farkli pantolon"
    # iki kisiyi ayiramiyordu; iki parca ayirabiliyor.
    APPEARANCE_BINS = 24
    W_UPPER = 1.00            # ust giysinin imzadaki agirligi
    W_LOWER = 0.80            # alt giysi (daha cok zemin/golge karisir, biraz dusuk)

    # Kutu ICI MSER ayarlari. Tum karede kullanilanla ayni olmamali:
    # burada kucuk ve ince bolgeler (yaka, kol, pantolon pacasi) aranir.
    PART_MSER_DELTA = 4       # kucuk = daha cok bolge, daha hassas
    PART_MSER_MIN_AREA = 60
    PART_MSER_MAX_AREA = 20000

    # --- Re-identification (kaybolan kisi geri gelince ayni renk) -----------
    REID_HIST_THRESHOLD = 0.38  # Bhattacharyya: bundan kucukse "ayni kisi"
    REID_MAX_DIST = 160.0       # ne kadar uzakta yeniden bulunabilir
    REID_MAX_AGE = 90           # kac kare hafizada tutulsun (~3 saniye)
    REID_BANK_SIZE = 30

    # --- Gorsellestirme ------------------------------------------------------
    SILHOUETTE_ALPHA = 0.70   # hareketli piksellerin renklendirme yogunlugu

    # --- Merkez ilgi bolgesi (ROI) ------------------------------------------
    # Ekranin ortasindaki kutu. Icindeki kisiler merkeze uzakliga gore siralanir.
    # Simdilik genis tutuldu; daraltmak icin oranlari kucult (veya --tune).
    ZONE_ENABLED = True
    ZONE_W_RATIO = 0.80       # ekran genisliginin yuzde kaci
    ZONE_H_RATIO = 0.88       # ekran yuksekliginin yuzde kaci
    ZONE_HIGHLIGHT_N = 1      # merkeze en yakin kac kisi vurgulansin


STAGE_ORDER = ["1 Ham kare", "2 MOG2 ham", "3 Golge atildi",
               "4 Morfoloji", "5 Adaylar", "6 Siluet"]


# ============================================================== ayar paneli
def make_tuner(cfg):
    """Canli esik ayari icin trackbar paneli. Sahada ayar yapmanin en hizli yolu."""
    win = "Ayarlar"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 430, 300)
    cv2.createTrackbar("BG var", win, cfg.BG_VAR_THRESHOLD, 120, lambda v: None)
    cv2.createTrackbar("BG ratio %", win, int(cfg.BG_BACKGROUND_RATIO * 100), 99, lambda v: None)
    cv2.createTrackbar("Min alan/100", win, cfg.MIN_AREA // 100, 200, lambda v: None)
    cv2.createTrackbar("HOG esik x100", win, int(cfg.HOG_HIT_THRESHOLD * 100) + 100, 300, lambda v: None)
    cv2.createTrackbar("Max oran x100", win, int(cfg.MAX_ASPECT * 100), 200, lambda v: None)
    cv2.createTrackbar("Min hit", win, cfg.MIN_HITS, 15, lambda v: None)
    cv2.createTrackbar("Bolge W %", win, int(cfg.ZONE_W_RATIO * 100), 100, lambda v: None)
    cv2.createTrackbar("Bolge H %", win, int(cfg.ZONE_H_RATIO * 100), 100, lambda v: None)
    return win


def read_tuner(win, cfg, det):
    cfg.BG_VAR_THRESHOLD = max(4, cv2.getTrackbarPos("BG var", win))
    cfg.MIN_AREA = max(200, cv2.getTrackbarPos("Min alan/100", win) * 100)
    cfg.HOG_HIT_THRESHOLD = (cv2.getTrackbarPos("HOG esik x100", win) - 100) / 100.0
    cfg.MAX_ASPECT = max(0.2, cv2.getTrackbarPos("Max oran x100", win) / 100.0)
    cfg.MIN_HITS = max(1, cv2.getTrackbarPos("Min hit", win))
    cfg.ZONE_W_RATIO = max(0.1, cv2.getTrackbarPos("Bolge W %", win) / 100.0)
    cfg.ZONE_H_RATIO = max(0.1, cv2.getTrackbarPos("Bolge H %", win) / 100.0)
    cfg.BG_BACKGROUND_RATIO = max(0.05, cv2.getTrackbarPos("BG ratio %", win) / 100.0)
    det.bg.setVarThreshold(cfg.BG_VAR_THRESHOLD)
    det.bg.setBackgroundRatio(cfg.BG_BACKGROUND_RATIO)


# ============================================================== ana dongu
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="kamera indeksi veya video dosyasi")
    ap.add_argument("--width", type=int, default=Config.PROC_WIDTH)
    ap.add_argument("--mode", choices=list(presets.PRESETS), default="uzak",
                    help="kamera yerlesimi: uzak (tam boy) | orta | yakin (masa basi webcam)")
    ap.add_argument("--boxes", action="store_true",
                    help="siluetin yaninda kutu da ciz (yakin modda zaten acik)")
    ap.add_argument("--kutu", action="store_true",
                    help="SADECE kutu ciz, siluet cizme (hareket eden nesneyi "
                         "kutu icine al)")
    ap.add_argument("--kenar", type=float, default=None,
                    help="maskeyi Frei-Chen kenar enerjisiyle suz. DIKKAT: esik "
                         "sahneye ozeldir, yanlis deger uzaktaki kisileri siler. "
                         "Olcmeden kullanma.")
    ap.add_argument("--eski", action="store_true",
                    help="2026-08-24 oncesi davranisa don: kenar kaniti ve kutu "
                         "kararliligi kapali, sabit skorlar ve tek BOX_ALPHA")
    ap.add_argument("--tune", action="store_true", help="esik ayar panelini ac")
    ap.add_argument("--stages", action="store_true", help="tum asama pencerelerini ac")
    ap.add_argument("--no-hog", action="store_true", help="HOG dogrulamayi kapat")
    ap.add_argument("--no-zone", action="store_true", help="merkez bolgesini kapat")
    ap.add_argument("--record", default=None, help="cikisi bu mp4 dosyasina kaydet")
    args = ap.parse_args()

    cfg = Config()
    presets.apply(cfg, args.mode)
    cfg.PROC_WIDTH = args.width
    if args.no_zone:
        cfg.ZONE_ENABLED = False
    if args.kenar is not None:
        cfg.EDGE_MASK = args.kenar

    # --eski: bugun eklenen iki davranisi da kapatir. Ikisi de ayar arkasinda
    # oldugu icin kod degistirmeden tam olarak onceki hale donulur.
    if args.eski:
        cfg.EDGE_SCORE = False
        cfg.EDGE_MASK = 0.0
        cfg.BOX_STABLE = False
        print("ESKI MOD: kenar kaniti kapali, kutu kararliligi kapali")
    print(f"Mod: {args.mode}  (MAX_ASPECT={cfg.MAX_ASPECT}  MIN_AREA={cfg.MIN_AREA}  "
          f"HOG tam kare tarama={'kapali' if cfg.HOG_FULL_EVERY == 0 else cfg.HOG_FULL_EVERY})")

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src, cv2.CAP_DSHOW if isinstance(src, int) else cv2.CAP_ANY)
    if not cap.isOpened():
        print(f"Kaynak acilamadi: {args.source}")
        return

    if isinstance(src, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    det = HybridDetector(cfg, enable_hog=not args.no_hog)
    trk = Tracker(cfg, seed=None)

    tuner = make_tuner(cfg) if args.tune else None
    writer = None

    open_stages = set(STAGE_ORDER) if args.stages else set()
    shown_stages = set()     # su an acik pencereler (hangisini kapatacagimizi bilmek icin)
    show_mosaic = False
    # Yakin modda kutu varsayilan ACIK: kadraj sadece bas+ust govde oldugunda
    # siluetin siniri gozle net secilmiyor, kutu referans veriyor.
    draw_boxes = args.boxes or args.mode == "yakin"
    box_only = args.kutu
    paused = False
    step = False
    times = deque(maxlen=30)
    shot = 0
    view = None

    print(__doc__)

    while True:
        if not paused or step:
            ok, raw = cap.read()
            if not ok:
                print("Kare okunamadi, bitti.")
                break
            step = False

            # Sabit isleme genisligi: performans ve esikler oynamasin
            if raw.shape[1] != cfg.PROC_WIDTH:
                s = cfg.PROC_WIDTH / raw.shape[1]
                frame = cv2.resize(raw, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            else:
                frame = raw.copy()

            if tuner:
                read_tuner(tuner, cfg, det)

            t0 = time.perf_counter()

            # 1) Tespit  (tracker'in guvendigi kutular dedektore geri beslenir)
            dets, mask = det.detect(frame, trusted_boxes=trk.confirmed_boxes())

            # 2) Takip + renk atama
            tracks = trk.update(dets, frame)

            times.append(time.perf_counter() - t0)
            fps = 1.0 / max(np.mean(times), 1e-6)

            flags = ("HOG:" + ("on" if det.use_hog else "off") +
                     " MSER:" + ("on" if det.use_mser else "off") +
                     " bolge:" + ("on" if cfg.ZONE_ENABLED else "off"))

            # 3) Cizim: siluet + iz + etiket + merkez bolgesi
            view, ranked = views.render(frame, mask, tracks, cfg, fps,
                                        len(dets), flags, draw_boxes=draw_boxes,
                                        box_only=box_only)

            # 4) Asama pencereleri - sadece gerekiyorsa hesapla (bedava degil)
            if open_stages or show_mosaic:
                stages = views.build_stages(frame, det, tracks, mask, cfg)

                for name in open_stages:
                    if name in stages:
                        cv2.imshow(name, stages[name])
                for name in shown_stages - open_stages:
                    cv2.destroyWindow(name)
                shown_stages = set(open_stages)

                if show_mosaic:
                    imgs = [stages[n] for n in STAGE_ORDER if n in stages]
                    cv2.imshow("Mozaik - tum asamalar", views.mosaic(imgs, cols=3))
            elif shown_stages:
                for name in shown_stages:
                    cv2.destroyWindow(name)
                shown_stages = set()

            if args.record:
                if writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(args.record, fourcc, 20.0,
                                             (view.shape[1], view.shape[0]))
                writer.write(view)

            cv2.imshow("Insan Tespit + Renk Atama", view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            paused = not paused
        elif key == ord("n"):
            step = True
        elif ord("1") <= key <= ord("6"):
            name = STAGE_ORDER[key - ord("1")]
            open_stages ^= {name}          # varsa cikar, yoksa ekle
            print(("acildi : " if name in open_stages else "kapandi: ") + name)
        elif key == ord("0"):
            show_mosaic = not show_mosaic
            if not show_mosaic:
                cv2.destroyWindow("Mozaik - tum asamalar")
        elif key == ord("z"):
            cfg.ZONE_ENABLED = not cfg.ZONE_ENABLED
        elif key == ord("b"):
            draw_boxes = not draw_boxes
        elif key == ord("k"):
            box_only = not box_only
            print("kutu modu: " + ("ACIK (sadece kutu)" if box_only else "kapali"))
        elif key == ord("m"):
            det.use_mser = not det.use_mser
        elif key == ord("h"):
            if det.hog is None:
                print("HOG bu OpenCV surumunde yok, acilamaz.")
            else:
                det.use_hog = not det.use_hog
        elif key == ord("r"):
            trk = Tracker(cfg)
            print("Tracker sifirlandi.")
        elif key == ord("x"):
            # Arka plan modelini bastan kur. Program basladiginda kadrajdaysan,
            # kendin modele islenirsin ve yerinden kalkinca geride hayalet kutu
            # kalir. Kadrajdan cik, 'x' bas, model temiz sahneyi ogrensin.
            det.reset_background()
            trk = Tracker(cfg)
            print("Arka plan modeli ve tracker sifirlandi - kadraji bos birak.")
        elif key == ord("s") and view is not None:
            name = f"kare_{shot:03d}.png"
            cv2.imwrite(name, view)
            print("Kaydedildi:", name)
            shot += 1

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
