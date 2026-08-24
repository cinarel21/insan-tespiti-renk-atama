"""
YAKIN MESAFE (masa basi webcam) senaryosu testi.

Gercek kullanimda ortaya cikan sorun: kullanici masada oturuyor, kameraya yakin,
sadece BAS ve UST GOVDE goruntude. Sonuc: tek kisi IKI ID aliyordu.

Iki sebep vardi:
  1. MAX_ASPECT = 0.90 -> "insan dikeydir" varsayimi. Yakinda oturan biri
     GENISTIR (w/h > 1). Butun govde kutusu bu filtreye takilip eleniyor,
     geriye sadece dar parcalar (bas, omuz) kaliyor.
  2. FRAG_MAX_Y_GAP = 34 px sabit. Yakinda her sey buyuk oldugu icin bas ile
     govde arasindaki bosluk 34 px'i asiyor, parcalar birlesmiyor.

Bu test iki ayari karsilastirir ve tek kisinin tek ID aldigini dogrular.

Calistirma:
    python test_yakin.py
    python test_yakin.py --show
"""

import argparse

import cv2
import numpy as np

from detector import HybridDetector
from main import Config
from presets import apply_yakin
from selftest import make_background
from tracker import Tracker

W, H = 640, 480


def draw_closeup_person(img, cx, cy, scale=1.0, shirt=(70, 90, 180)):
    """
    Masa basi webcam gorunumu: buyuk bas + omuzlar + ust govde.
    Bacak yok, govde GENIS (w/h > 1) - gercek webcam kadrajinin ta kendisi.
    """
    head_r = int(70 * scale)
    cv2.circle(img, (int(cx), int(cy - 110 * scale)), head_r, (150, 172, 198), -1)
    # sac
    cv2.ellipse(img, (int(cx), int(cy - 130 * scale)),
                (head_r, int(head_r * 0.8)), 0, 180, 360, (45, 40, 38), -1)
    # boyun
    cv2.rectangle(img, (int(cx - 22 * scale), int(cy - 60 * scale)),
                  (int(cx + 22 * scale), int(cy - 20 * scale)), (140, 162, 188), -1)
    # omuzlar + govde: GENIS
    cv2.ellipse(img, (int(cx), int(cy + 130 * scale)),
                (int(190 * scale), int(150 * scale)), 0, 180, 360, shirt, -1)


def build(frame_idx, bg):
    """Sahne bos baslar; kisi 30. karede girer ve hafifce saga sola kimildar."""
    img = bg.copy()
    if frame_idx < 30:
        return img
    k = frame_idx - 30
    cx = 320 + 26 * np.sin(k * 0.09)      # dogal kucuk hareket
    cy = 300 + 8 * np.sin(k * 0.13)
    draw_closeup_person(img, cx, cy)
    return img


def run(cfg, frames=150, show=False, title=""):
    det = HybridDetector(cfg)
    trk = Tracker(cfg, seed=7)
    bg = make_background()

    life, active = {}, []
    for i in range(frames):
        f = build(i, bg)
        dets, mask = det.detect(f, trusted_boxes=trk.confirmed_boxes())
        tracks = trk.update(dets, f)
        active.append(len(tracks))
        for t in tracks:
            life[t.id] = life.get(t.id, 0) + 1

        if show:
            import views
            view, _ = views.render(f, mask, tracks, cfg, 0, len(dets),
                                   title, draw_boxes=True)
            cv2.imshow(title, view)
            if cv2.waitKey(25) & 0xFF == ord("q"):
                break
    if show:
        cv2.destroyAllWindows()

    stable = sorted(k for k, v in life.items() if v >= 10)
    return stable, float(np.mean(active))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    print("=" * 70)
    print("YAKIN MESAFE (masa basi webcam) TESTI  -  tek kisi, tek ID bekleniyor")
    print("=" * 70)

    # --- Eski ayarlar: uzak/tam boy insan varsayimi ---
    old = Config()
    old.MAX_ASPECT = 0.90
    old.FRAG_Y_GAP_RATIO = 0.0      # sadece sabit piksel esigi
    old.FRAG_MAX_Y_GAP = 34
    s_old, a_old = run(old, show=args.show, title="ESKI ayarlar")

    # --- Yeni: yakin mesafe ayarlari ---
    new = Config()
    apply_yakin(new)
    s_new, a_new = run(new, show=args.show, title="YAKIN mod")

    print(f"  ESKI ayarlar : {len(s_old)} kararli ID {s_old}   ort.aktif={a_old:.2f}")
    print(f"  YAKIN mod    : {len(s_new)} kararli ID {s_new}   ort.aktif={a_new:.2f}")
    print("-" * 70)

    ok = len(s_new) == 1
    print("  [OK] Yakin modda tek kisi TEK ID aldi."
          if ok else f"  [X] Hala {len(s_new)} ID var.")
    print("=" * 70)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
