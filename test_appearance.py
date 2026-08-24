"""
Appearance signature'in AYIRT ETME gucunu olcer.

Sorulan soru: iki parcali imza (ust giysi + alt giysi), tek histograma gore
gercekten daha mi iyi ayiriyor?

Kritik senaryo "AYNI TISORT, FARKLI PANTOLON": tek histogram bu iki kisiyi
karistirir, cunku govde pikselleri ayni renktedir. Iki parcali imza ust
mesafeyi ~0 bulur ama alt mesafeyi buyuk bulur ve toplam mesafe esigi asar.

Calistirma:
    python test_appearance.py
"""


import cv2
import numpy as np

import appearance
from main import Config
from selftest import make_background, draw_person

W, H = 640, 480


def person_frame(bg, shirt, pants, cx=320):
    img = bg.copy()
    draw_person(img, cx, 430, 300, shirt=shirt, pants=pants)
    # kutu: draw_person'in cizdigi govdeyi saracak sekilde
    hw = int(300 * 0.16)
    return img, (cx - hw - 6, 430 - 300 - 6, cx + hw + 6, 430 + 6)


def single_hist(frame, box, bins=24):
    """Eski yontem: kutunun ortasindan TEK histogram."""
    x1, y1, x2, y2 = [int(v) for v in box]
    w, h = x2 - x1, y2 - y1
    roi = frame[max(0, y1 + int(0.15 * h)):y1 + int(0.60 * h),
                max(0, x1 + int(0.22 * w)):x1 + int(0.78 * w)]
    if roi.size == 0:
        return None
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    hist = cv2.calcHist([lab], [1, 2], None, [bins, bins], [0, 256, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist


def single_dist(a, b):
    if a is None or b is None:
        return 0.5
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


KIRMIZI = (45, 45, 200)
MAVI = (200, 80, 40)
SIYAH = (38, 38, 42)
BEJ = (150, 190, 215)

CASES = [
    # (aciklama, kisi1(tisort,pantolon), kisi2(tisort,pantolon), ayni_kisi_mi)
    ("Ayni kisi (kirmizi/siyah)      ", (KIRMIZI, SIYAH), (KIRMIZI, SIYAH), True),
    ("AYNI tisort, FARKLI pantolon   ", (KIRMIZI, SIYAH), (KIRMIZI, BEJ), False),
    ("FARKLI tisort, ayni pantolon   ", (KIRMIZI, SIYAH), (MAVI, SIYAH), False),
    ("Her sey farkli                 ", (KIRMIZI, SIYAH), (MAVI, BEJ), False),
]


def main():
    cfg = Config()
    mser = appearance.make_mser(cfg)
    bg = make_background()

    print("=" * 74)
    print("APPEARANCE SIGNATURE AYIRT ETME TESTI")
    print("=" * 74)
    print("Mesafe: 0 = ayni kisi, 1 = tamamen farkli")
    print(f"Re-ID esigi: {cfg.REID_HIST_THRESHOLD}  "
          "(bunun ALTI 'ayni kisi' demektir)\n")
    print(f"{'Senaryo':<32}{'TEK hist':>10}{'IKI parca':>11}   Sonuc")
    print("-" * 74)

    fails = []
    for desc, (s1, p1), (s2, p2), same in CASES:
        f1, b1 = person_frame(bg, s1, p1, cx=250)
        f2, b2 = person_frame(bg, s2, p2, cx=250)

        d_single = single_dist(single_hist(f1, b1), single_hist(f2, b2))
        a1 = appearance.compute(f1, b1, mser, cfg)
        a2 = appearance.compute(f2, b2, mser, cfg)
        d_parts = appearance.distance(a1, a2, cfg)

        thr = cfg.REID_HIST_THRESHOLD
        ok_single = (d_single < thr) == same
        ok_parts = (d_parts < thr) == same

        mark = lambda ok: "dogru" if ok else "YANLIS"
        print(f"{desc:<32}{d_single:>10.3f}{d_parts:>11.3f}   "
              f"tek={mark(ok_single):6s} iki={mark(ok_parts)}")

        if not ok_parts:
            fails.append(desc.strip())

    print("-" * 74)

    print()
    if fails:
        print("Basarisiz senaryolar (iki parcali):", fails)
    else:
        print("[OK] Iki parcali imza TUM senaryolari dogru bildi.")
    print("=" * 74)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
