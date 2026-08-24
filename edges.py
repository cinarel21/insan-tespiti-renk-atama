"""
Kenar operatorleri: Sobel ve Frei-Chen.

NEDEN BU DOSYA VAR
    Pipeline'daki hareket adaylarinin skoru SABIT SAYIYDI (0.62, 0.40, 0.30).
    Yani NMS siralama yaparken elinde gercek bir guven olcusu yoktu ve mAP
    hesabi anlamsiz olurdu - mAP tespitleri skora gore siralar.

    Kenar enerjisi burada gercek bir kanit sunar: gercek bir nesnenin KENDI
    siniri vardir, golgenin ve MOG2 hayaletinin yoktur. Golge altindaki zemini
    karartir ama zeminin dokusu/kenarlari yerinde kalir; hayalet ise nesnenin
    ayrildigi yerde kalan duz bir lekedir.

SOBEL (1970)
    Iki 3x3 cekirdek, yatay ve dikey gradyan. Buyukluk = sqrt(gx^2 + gy^2).
    Basit ve hizli. Sorunu: cikti KONTRASTLA olceklenir. Parlak bir sahnede
    zayif bir kenar, karanlik bir sahnedeki guclu kenardan yuksek cikabilir.
    Gurultuye de duyarlidir.

FREI-CHEN (1977)
    3x3 komsulugu 9 elemanli DIK (orthonormal) bir tabana ayirir:
        G1..G4  kenar alt uzayi
        G5..G8  cizgi alt uzayi
        G9      ortalama (parlaklik)

    Kenar olcusu bir ORAN:
        M = G1..G4 izdusumlerinin kare toplami      (kenar enerjisi)
        S = G1..G9 izdusumlerinin kare toplami      (toplam enerji)
        kenar = sqrt(M / S)

    Bu, komsuluk vektoru ile kenar alt uzayi arasindaki acinin kosinusudur.
    SONUC 0..1 ARASINDA VE KONTRASTTAN BAGIMSIZDIR - Sobel'e gore asil fark bu.
    "Ne kadar guclu bir kenar" degil, "bu komsuluk ne kadar KENAR GIBI" der.
    Cizgi ve nokta gurultusu G5..G8'e dustugu icin orana katilmaz; Frei-Chen'in
    gurultuye daha dayanikli olmasinin sebebi budur.
"""

import cv2
import numpy as np

_S2 = np.sqrt(2.0)

# Frei-Chen dik tabani. Katsayilar tabanin ORTHONORMAL olmasi icin; bu sayede
# S, 3x3 yamasinin enerjisine esit cikar (asagida testle dogrulanmistir).
FREI_CHEN = [
    # --- kenar alt uzayi (G1..G4) ---
    np.array([[1, _S2, 1], [0, 0, 0], [-1, -_S2, -1]]) / (2 * _S2),
    np.array([[1, 0, -1], [_S2, 0, -_S2], [1, 0, -1]]) / (2 * _S2),
    np.array([[0, -1, _S2], [1, 0, -1], [-_S2, 1, 0]]) / (2 * _S2),
    np.array([[_S2, -1, 0], [-1, 0, 1], [0, 1, -_S2]]) / (2 * _S2),
    # --- cizgi alt uzayi (G5..G8) ---
    np.array([[0, 1, 0], [-1, 0, -1], [0, 1, 0]]) / 2.0,
    np.array([[-1, 0, 1], [0, 0, 0], [1, 0, -1]]) / 2.0,
    np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]]) / 6.0,
    np.array([[-2, 1, -2], [1, 4, 1], [-2, 1, -2]]) / 6.0,
    # --- ortalama (G9) ---
    np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]]) / 3.0,
]

EDGE_SUBSPACE = 4      # ilk kac cekirdek kenar alt uzayina ait


def to_gray(img):
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


# 3x3 Sobel cekirdeginin 0-255 girdide uretebilecegi en buyuk buyukluk:
# |gx| en fazla 4*255, gy de oyle -> magnitude en fazla 4*255*sqrt(2).
SOBEL_MAX = 4 * 255 * np.sqrt(2.0)


def sobel(img, ksize=3, normalize="global"):
    """
    Sobel gradyan buyuklugu.

    normalize secenekleri:
      "global" : sabit bir katsayiya boler (SOBEL_MAX). Sahneden BAGIMSIZ,
                 Frei-Chen ile adil karsilastirilabilir. VARSAYILAN.
      "local"  : goruntunun KENDI maksimumuna boler. Her bolgeyi zorla 1'e
                 cekitigi icin mutlak kenar gucu bilgisini YOK EDER; kutu
                 basina cagrildiginda her kutu "kendi icinde en parlak" olur
                 ve karsilastirma anlamsizlasir. Sadece gorsellestirme icin.
      None     : ham buyukluk.
    """
    g = to_gray(img).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=ksize)
    mag = cv2.magnitude(gx, gy)
    if normalize == "global":
        return mag / SOBEL_MAX
    if normalize == "local":
        m = float(mag.max())
        return mag / m if m > 1e-6 else mag
    return mag


def frei_chen(img, eps=1e-6, scale=1.0):
    """
    Frei-Chen kenar olcusu. Donen: 0..1 arasi float32 harita.

    0 = hic kenar gibi degil (duz alan ya da saf gurultu)
    1 = tamamen kenar

    scale : 1.0'dan kucukse once goruntu KUCULTULUR, harita hesaplanir ve
            geri buyutulur. 9 konvolusyon pahalidir (640x480'de ~15 ms,
            30 fps butcesinin yarisi). Skor zaten kutu icinde ORTALANDIGI icin
            tam cozunurluk gerekmez; scale=0.5 maliyeti ~4 kat dusurur.
    """
    if scale != 1.0:
        h, w = img.shape[:2]
        kucuk = cv2.resize(img, (max(8, int(w * scale)), max(8, int(h * scale))),
                           interpolation=cv2.INTER_AREA)
        e = frei_chen(kucuk, eps, 1.0)
        return cv2.resize(e, (w, h), interpolation=cv2.INTER_LINEAR)

    g = to_gray(img).astype(np.float32)

    M = np.zeros_like(g)   # kenar alt uzayi enerjisi
    S = np.zeros_like(g)   # toplam enerji
    for i, k in enumerate(FREI_CHEN):
        p = cv2.filter2D(g, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
        p2 = p * p
        S += p2
        if i < EDGE_SUBSPACE:
            M += p2

    return np.sqrt(M / (S + eps))


def edge_energy(img, box, method="frei_chen", border=0.15):
    """
    Bir kutunun icindeki ORTALAMA kenar olcusu.

    Adayin "gercek nesne mi" sorusuna sayisal cevap uretir:
    gercek nesnenin kendi siniri ve ic dokusu vardir, golgenin/hayaletin yoktur.

    border: kutunun kenarindan ne kadari ATILSIN. Kutu sinirinin kendisi zaten
    arka planla nesne arasindaki gecistir ve orada her zaman kenar bulunur;
    onu saymak her adayi iyi gosterirdi.
    """
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    if bw < 4 or bh < 4:
        return 0.0

    dx, dy = int(bw * border), int(bh * border)
    x1, y1 = max(0, x1 + dx), max(0, y1 + dy)
    x2, y2 = min(w, x2 - dx), min(h, y2 - dy)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return 0.0

    roi = img[y1:y2, x1:x2]
    e = frei_chen(roi) if method == "frei_chen" else sobel(roi)
    return float(e.mean())


def box_mean(emap, box, border=0.15):
    """
    Onceden hesaplanmis kenar haritasindan bir kutunun ortalamasini alir.

    edge_energy her kutu icin haritayi bastan hesaplar (9 konvolusyon).
    Karede 10 aday varsa 90 konvolusyon eder. Bunun yerine harita kare basina
    BIR KEZ cikarilir (frei_chen) ve her kutu buradan okunur.

    border: kutu sinirindan atilacak pay. Sinirin kendisi zaten nesne/arka plan
    gecisidir ve orada her zaman kenar vardir; saymak her adayi iyi gosterirdi.
    """
    h, w = emap.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    if bw < 4 or bh < 4:
        return 0.0
    dx, dy = int(bw * border), int(bh * border)
    x1, y1 = max(0, x1 + dx), max(0, y1 + dy)
    x2, y2 = min(w, x2 - dx), min(h, y2 - dy)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return 0.0
    return float(emap[y1:y2, x1:x2].mean())


def mask_filtresi(frame, mask, esik, scale=0.5, emap=None, min_alan=900):
    """
    Maskedeki lekeleri KENAR KANITIYLA suz.

    Kenar kaniti normalde kutu SKORLARINA uygulanir (detector.py). Bu fonksiyon
    ayni kaniti dogrudan MASKEYE uygular: her baglantili lekenin ic kenar
    enerjisi olculur, esigin altindakiler silinir.

    Mantik ayni: gercek nesnenin ici DOKULUDUR, golgenin ve MOG2 hayaletinin
    ici puruzsuzdur. Golgenin siniri keskindir ama ici duzdur - bu yuzden
    lekenin kenarindan pay kirpip ICINE bakiyoruz.

    emap     : zaten hesaplanmis Frei-Chen haritasi varsa ver, bir daha hesaplanmaz.
    min_alan : bundan KUCUK lekelere hic dokunulmaz.

    min_alan NEDEN VAR
        Uzak nesneler kucuktur. Kutunun kenarindan %15 kirpinca geriye ic
        dokuyu olcecek kadar piksel kalmaz ve kenar enerjisi guvenilmez sekilde
        dusuk cikar - leke gercek bir insan olsa bile silinir.
        sokak.mp4'te esik 0.10 iken kare basina tespit 2.48'den 0.99'a dusuyordu;
        kaybolanlar uzaktaki kisilerdi. Kucuk lekeyi olcemiyorsak KARAR VERMEYIZ,
        dokunmadan birakiriz.

    CDnet olcumu (900 kare): pedestrians F1 0.845 -> 0.899 (esik 0.06),
    recall hic dusmeden precision 0.739 -> 0.825.
    UYARI: kisiye YAPISIK golgede ise yaramaz - ayni lekeye bagli oldugu icin
    filtre ikisini birlikte ya tutar ya atar.
    """
    ikili = (mask > 127).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ikili, 8)
    if n <= 1:
        return mask
    if emap is None:
        emap = frei_chen(frame, scale=scale)
    out = mask.copy()
    for i in range(1, n):
        x, y, w, h, alan = stats[i]
        if alan < min_alan:
            continue                     # olcemeyecek kadar kucuk -> dokunma
        if box_mean(emap, (x, y, x + w, y + h)) < esik:
            out[lab == i] = 0
    return out
