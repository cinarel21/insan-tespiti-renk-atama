"""
Kamera yerlesimine gore hazir ayar setleri.

Tek bir esik seti her mesafede calismaz. Ayni kod, kisinin goruntudeki
BUYUKLUGUNE ve DURUSUNA gore farkli varsayimlar ister:

  uzak  (varsayilan) : guvenlik kamerasi tarzi. Kisi tam boy, ayakta, kucuk.
                       Insan DIKEYDIR: w/h kabaca 0.15 - 0.90.
                       HOG bu durumda calisir (tam boy insana gore egitilmis).

  yakin              : masa basi webcam. Sadece bas + ust govde goruntude,
                       kisi BUYUK ve GENIS: w/h 1'i gecer.
                       HOG burada neredeyse hic tetiklenmez - tam boy insan
                       gormedigi icin. Tespit hareket tabanli yurur.

  orta               : ikisinin arasi (oda kamerasi, 2-4 metre).
"""


def apply_uzak(cfg):
    """Tam boy, uzak. Varsayilan degerler - guvenlik kamerasi senaryosu."""
    cfg.MIN_AREA = 1800
    cfg.MIN_HEIGHT = 60
    cfg.MIN_ASPECT = 0.15
    cfg.MAX_ASPECT = 0.90
    cfg.FRAG_MAX_Y_GAP = 34
    cfg.FRAG_MIN_X_OVERLAP = 0.35
    cfg.FRAG_Y_GAP_RATIO = 0.28
    cfg.DIST_GATE = 110.0
    cfg.HOG_FULL_EVERY = 12
    cfg.SPLIT_WIDE_BLOBS = True
    cfg.PERSON_ASPECT = 0.35
    return cfg


def apply_orta(cfg):
    """Oda kamerasi, 2-4 metre. Kisi tam boy ama buyuk."""
    apply_uzak(cfg)
    cfg.MIN_AREA = 3500
    cfg.MIN_HEIGHT = 110
    cfg.MAX_ASPECT = 1.10
    cfg.FRAG_MAX_Y_GAP = 55
    cfg.DIST_GATE = 150.0
    cfg.PERSON_ASPECT = 0.50
    return cfg


def apply_yakin(cfg):
    """
    Masa basi webcam: bas + ust govde.

    Kritik degisiklikler ve sebepleri:

    MAX_ASPECT 0.90 -> 1.90
        "Insan dikeydir" varsayimi burada YANLIS. Yakinda oturan birinin
        omuzlari, boyundan asagisi genistir; w/h rahatlikla 1'i gecer.
        0.90 sinirinda butun govde kutusu eleniyor, geriye sadece dar
        parcalar (bas, omuz ucu) kaliyor ve her biri AYRI ID aliyordu.

    MIN_AREA 1800 -> 9000
        Yakinda kisi cok buyuk gorunur. Esigi yukseltmek, elenen govde
        yerine gecen kucuk gurultu parcalarini de temizler.

    MIN_HEIGHT 60 -> 110
        Ayni gerekce.

    FRAG_MAX_Y_GAP 34 -> 90 (+ oranli esik)
        Yakinda bas ile govde arasindaki bosluk da buyur. Sabit 34 px esigi
        asilinca parcalar birlesmez, tek kisi iki kutuya bolunur.

    FRAG_MIN_X_OVERLAP 0.35 -> 0.22
        Bas, govdeden cok daha dardir; yatay ortusme orani dusuk cikar.
        Esik yuksek kalirsa bas govdeyle birlesmez.

    HOG_FULL_EVERY 12 -> 0 (kapali)
        HOG tam boy ayakta insana gore egitilmistir; masa basi kadrajinda
        neredeyse hic tetiklenmez. Bosuna her 12 karede bir ~20 ms harcamak
        yerine kapatilir. HOG dogrulama ('h' tusu) yine acik kalabilir.
    """
    cfg.MIN_AREA = 9000
    cfg.MIN_HEIGHT = 110
    cfg.MIN_ASPECT = 0.25
    cfg.MAX_ASPECT = 1.90
    cfg.FRAG_MAX_Y_GAP = 90
    cfg.FRAG_MIN_X_OVERLAP = 0.22
    cfg.FRAG_Y_GAP_RATIO = 0.35
    cfg.DIST_GATE = 190.0
    cfg.HOG_FULL_EVERY = 0
    cfg.MAX_LOST = 30          # yakinda kisi az hareket eder, sabir gerekir

    # BG_LEARNING_RATE 0.008 -> 0.001
    #     Masa basinda kisi neredeyse hic kipirdamaz. Varsayilan hizda MOG2
    #     onu ~125 karede arka plana OGRENIR ve maskeden siler; geriye sadece
    #     el/sac kenari gibi hareketli parcalar kalir. Gercek kamerada olculdu:
    #     kisi karelerin sadece %26'sinda ciziliyordu. 0.001 ile %54'e cikti.
    cfg.BG_LEARNING_RATE = 0.001

    # DRAW_MAX_LOST 6 -> 20
    #     Kisi durunca maskeden bir sure kaybolur ama HALA ORADADIR. Kisa
    #     tutmak kutunun yanip sonmesine yol acar. 20 ile %54 -> %63.
    cfg.DRAW_MAX_LOST = 20

    # Genis blob bolme KAPALI: yakinda tek kisi zaten genistir (omuzlar).
    # Acik birakmak tek kisiyi ikiye boler - tam kacindigimiz sey.
    cfg.SPLIT_WIDE_BLOBS = False
    return cfg


PRESETS = {"uzak": apply_uzak, "orta": apply_orta, "yakin": apply_yakin}


def apply(cfg, name):
    if name not in PRESETS:
        raise ValueError(f"Bilinmeyen mod: {name}. Secenekler: {list(PRESETS)}")
    return PRESETS[name](cfg)
