"""
Appearance signature (appearance signature) - kisiyi renginden tanima.

SORUN
    Onceki surumde her kisi TEK bir LAB histogramiyla temsil ediliyordu ve bu
    histogram, kutunun ortasindaki sabit bir dikdortgenden aliniyordu. Iki sikinti:

    1. Kutunun icindeki ARKA PLAN pikselleri de histograma giriyordu. Kisi acik
       renkli bir duvarin onunden koyu bir kapinin onune gecince imzasi kayiyor,
       re-id bozuluyordu.
    2. Tek histogram, "kirmizi tisort + siyah pantolon" ile "kirmizi tisort +
       bej pantolon" kisilerini AYIRT EDEMIYORDU.

COZUM - MSER'i dogru katmanda kullanmak
    MSER'i tum karede calistirmak yanlisti: "insan nerede?" bilmez, "kararli
    homojen bolge nerede?" bilir ve bir odada bunlarin cogu insan degildir
    (olcum: 5 aday, 3'u arka plan dairesi; 10 kararli ID, 8'i sahte).

    Ama kisi ZATEN BULUNDUKTAN SONRA, onun kutusunun ICINDE calistirilinca tam
    ihtiyacimiz olan seyi verir: bas / ust giysi / alt giysi ayrimi.

    Buradaki akis:
        kisi kutusu
          -> MSER ile kararli bolgeler
          -> bas bolgesini at (ten/sac rengi giysi degildir, herkeste benzer)
          -> kalanlari dikeyde UST ve ALT diye ayir
          -> her grubun MASKESI ile ayri LAB histogrami
          -> imza = (ust histogram, alt histogram)

    Kazanc: histogram artik dikdortgenden degil, gercek giysi PIKSELLERINDEN
    aliniyor. Arka plan disarida kaliyor ve iki parca ayri ayri karsilastiriliyor.

    MSER hicbir sey bulamazsa sabit dikdortgenlere dusulur - imza hep uretilir.
"""

import cv2
import numpy as np

# Kutu icindeki dikey bolgeler (kutu yuksekliginin orani olarak)
HEAD_END = 0.20      # bu orana kadar bas - imzaya KATILMAZ
SPLIT = 0.55         # ust giysi / alt giysi siniri
BODY_END = 0.95      # bunun altini alma (ayakkabi + zemin golgesi)

# Yatayda kenarlardan kirp: kutunun kenarlari cogunlukla arka plandir
SIDE_CROP = 0.18

MIN_PIXELS = 60      # bir parca imzasi icin gereken en az piksel


class Appearance:
    """Bir kisinin appearance signature: ust ve alt giysi histogramlari."""
    __slots__ = ("upper", "lower")

    def __init__(self, upper=None, lower=None):
        self.upper = upper
        self.lower = lower

    def is_empty(self):
        return self.upper is None and self.lower is None


def make_mser(cfg):
    """Kutu ICI kullanim icin MSER. Tum karede kullanilandan farkli ayarlanir."""
    m = cv2.MSER_create()
    m.setDelta(cfg.PART_MSER_DELTA)
    m.setMinArea(cfg.PART_MSER_MIN_AREA)
    m.setMaxArea(cfg.PART_MSER_MAX_AREA)
    return m


# ---------------------------------------------------------------- bolutleme
def garment_masks(roi, mser):
    """
    Kisi kutusunun icini MSER ile ust/alt giysi maskelerine ayirir.

    Donen: (ust_maske, alt_maske) - ikisi de uint8, 0/255. Bos olabilirler.
    """
    h, w = roi.shape[:2]
    upper = np.zeros((h, w), np.uint8)
    lower = np.zeros((h, w), np.uint8)
    if h < 20 or w < 10:
        return upper, lower

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    try:
        regions, _ = mser.detectRegions(gray)
    except cv2.error:
        return upper, lower

    box_area = float(h * w)
    x_lo, x_hi = SIDE_CROP * w, (1.0 - SIDE_CROP) * w

    for r in regions:
        # Cok kucuk (gurultu) veya cok buyuk (tum kutu = bilgi vermez) bolgeleri at
        if not (0.015 * box_area <= len(r) <= 0.60 * box_area):
            continue

        xs = r[:, 0].astype(np.int32)
        ys = r[:, 1].astype(np.int32)

        cy = ys.mean() / h
        cx = xs.mean()

        if cy < HEAD_END or cy > BODY_END:
            continue          # bas veya ayak/zemin
        if not (x_lo <= cx <= x_hi):
            continue          # kutu kenari - buyuk ihtimalle arka plan

        target = upper if cy < SPLIT else lower
        target[ys, xs] = 255

    return upper, lower


def _rect_mask(h, w, y0, y1):
    """MSER bos donerse kullanilan yedek: sabit dikdortgen bolge."""
    m = np.zeros((h, w), np.uint8)
    m[int(y0 * h):int(y1 * h), int(SIDE_CROP * w):int((1 - SIDE_CROP) * w)] = 255
    return m


def _hist(lab, mask, bins):
    """Maskelenmis bolgenin LAB a-b histogrami.

    L (parlaklik) kanali KULLANILMAZ: kisi golgeye girip cikinca L cok degisir,
    a ve b (renk) neredeyse sabit kalir.
    """
    if int(cv2.countNonZero(mask)) < MIN_PIXELS:
        return None
    hist = cv2.calcHist([lab], [1, 2], mask, [bins, bins], [0, 256, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist


def compute(frame, box, mser, cfg):
    """Bir kutudan appearance signature cikar. Her zaman bir Appearance dondurur."""
    H, W = frame.shape[:2]
    x1 = max(0, int(box[0])); y1 = max(0, int(box[1]))
    x2 = min(W, int(box[2])); y2 = min(H, int(box[3]))
    if x2 - x1 < 10 or y2 - y1 < 24:
        return Appearance()

    roi = frame[y1:y2, x1:x2]
    h, w = roi.shape[:2]
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)

    up_mask, low_mask = garment_masks(roi, mser)

    # MSER bir parcayi bulamadiysa o parca icin dikdortgene dus.
    # Imzasiz kalmak, kaba imzadan daha kotudur.
    if cv2.countNonZero(up_mask) < MIN_PIXELS:
        up_mask = _rect_mask(h, w, HEAD_END, SPLIT)
    if cv2.countNonZero(low_mask) < MIN_PIXELS:
        low_mask = _rect_mask(h, w, SPLIT, BODY_END)

    bins = cfg.APPEARANCE_BINS
    return Appearance(_hist(lab, up_mask, bins), _hist(lab, low_mask, bins))


# ---------------------------------------------------------------- karsilastirma
def _bhatt(a, b):
    """Bhattacharyya mesafesi: 0 = ayni, 1 = tamamen farkli."""
    if a is None or b is None:
        return None
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


def distance(a, b, cfg):
    """
    Iki imza arasindaki mesafe (0 = ayni kisi, 1 = tamamen farkli).

    Ust ve alt ayri ayri karsilastirilip agirlikli ortalanir. Iste "ayni tisort,
    farkli pantolon" ayrimi burada dogar: ust mesafe 0'a yakin cikar ama alt
    mesafe buyuk olur ve toplam mesafe esigin ustune ciker.

    Bir parca eksikse (o bolge gorunmuyor) sadece digeri kullanilir.
    """
    if a is None or b is None:
        return 0.5                     # bilgi yok -> notr

    du = _bhatt(a.upper, b.upper)
    dl = _bhatt(a.lower, b.lower)

    wu, wl = cfg.W_UPPER, cfg.W_LOWER
    if du is None and dl is None:
        return 0.5
    if du is None:
        return dl
    if dl is None:
        return du
    return (wu * du + wl * dl) / (wu + wl)


def blend(old, new, alpha):
    """
    Imzayi YAVAS guncelle (ustel hareketli ortalama).

    Hizli guncellersen kisi bir arka planin onunden gecerken imza kayar ve
    re-id bozulur; hic guncellemezsen isik degisimine uyum saglayamaz.
    """
    if old is None:
        return new
    if new is None:
        return old

    def mix(o, n):
        if o is None:
            return n
        if n is None:
            return o
        return cv2.addWeighted(o, 1.0 - alpha, n, alpha, 0)

    return Appearance(mix(old.upper, new.upper), mix(old.lower, new.lower))
