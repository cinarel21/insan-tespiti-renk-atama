"""
Kamerasiz dogrulama testi.

Sentetik bir sahne uretir (dokulu arka plan + hareket eden iki "insan" silueti),
tum pipeline'i calistirir ve sunlari kontrol eder:
  - modul zinciri hatasiz calisiyor mu
  - kac ID uretildi (2 kisi -> 2 ID beklenir; ID sismesi takip bozuklugudur)
  - ID'ler kare boyunca sabit kaldi mi
  - her ID'nin rengi degismedi mi
  - kisi gecici olarak kaybolup geri gelince AYNI ID + AYNI RENGI aldi mi (re-id)

Calistirma:
    python selftest.py
    python selftest.py --show     # gorsel olarak izle
"""

import argparse

import cv2
import numpy as np

from detector import HybridDetector
from tracker import Tracker
from main import Config


W, H = 640, 480


def make_background(seed=7):
    """Dokulu, sabit bir arka plan. Duz gri arka plan MOG2'yi gercekci sinamaz."""
    rng = np.random.default_rng(seed)
    bg = np.zeros((H, W, 3), np.uint8)
    bg[:] = (60, 65, 70)
    for _ in range(140):
        x, y = rng.integers(0, W), rng.integers(0, H)
        r = int(rng.integers(6, 40))
        col = tuple(int(c) for c in rng.integers(35, 110, 3))
        cv2.circle(bg, (x, y), r, col, -1)
    bg = cv2.GaussianBlur(bg, (7, 7), 0)
    cv2.rectangle(bg, (0, H - 90), (W, H), (48, 52, 58), -1)  # zemin
    return bg


def draw_person(img, cx, foot_y, height, shirt, pants=(40, 40, 45)):
    """Kabaca insan silueti: bas + govde + iki bacak."""
    hw = int(height * 0.16)                 # yari genislik
    head_r = int(height * 0.10)
    head_c = (int(cx), int(foot_y - height + head_r))
    torso_top = head_c[1] + head_r
    torso_bot = int(foot_y - height * 0.45)

    cv2.circle(img, head_c, head_r, (150, 170, 195), -1)
    cv2.rectangle(img, (int(cx - hw), torso_top), (int(cx + hw), torso_bot), shirt, -1)
    cv2.rectangle(img, (int(cx - hw), torso_bot), (int(cx - 3), int(foot_y)), pants, -1)
    cv2.rectangle(img, (int(cx + 3), torso_bot), (int(cx + hw), int(foot_y)), pants, -1)


# Zaman cizelgesi (kare no)
ENTER = 30           # kisiler bu kareden sonra sahneye girer
GAP_START, GAP_END = 100, 125   # kisi B bu arada sahneden cikar (re-id testi)


def build_scene(frame_idx, bg):
    """
    Sahne BOS baslar, kisiler ENTER karesinde girer.

    Bos baslamak kasitli ve gercekci: MOG2 arka plan modelini temiz ogrenmeli.
    Program basladiginda kadrajda duran biri modele islenir ve yerinden
    kalkinca geride kalici bir "hayalet" on plan blobu birakir. Gercek
    kullanimda da kamerayi bos sahneyle baslatmak (veya x tusuyla modeli
    sifirlamak) gerekir.
    """
    img = bg.copy()
    truth = {}
    if frame_idx < ENTER:
        return img, truth

    k = frame_idx - ENTER

    # kisi A: kirmizi tisort, sol -> sag
    ax = 340 + k * 1.6
    if ax < W + 40:
        draw_person(img, ax, 400, 230, shirt=(45, 45, 200))
        truth["A"] = ax

    # kisi B: yesil tisort, daha hizli, ortada bir sure kayboluyor
    bx = 40 + k * 2.2
    if not (GAP_START <= frame_idx <= GAP_END) and bx < W + 40:
        draw_person(img, bx, 430, 265, shirt=(60, 190, 70))
        truth["B"] = bx

    return img, truth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--save", metavar="KLASOR", default=None,
                    help="ornek kareleri ve asama mozaigini PNG olarak kaydet")
    ap.add_argument("--frames", type=int, default=175)
    args = ap.parse_args()

    cfg = Config()
    cfg.PROC_WIDTH = W
    det = HybridDetector(cfg)
    trk = Tracker(cfg, seed=42)

    bg = make_background()

    seen_colors = {}     # id -> renk (degisirse hata)
    per_frame_ids = []
    id_lifetime = {}
    before_gap, after_gap = set(), set()

    for i in range(args.frames):
        frame, _truth = build_scene(i, bg)

        dets, mask = det.detect(frame, trusted_boxes=trk.confirmed_boxes())
        tracks = trk.update(dets, frame)

        ids = sorted(t.id for t in tracks)
        per_frame_ids.append(ids)
        if i == GAP_START - 5:
            before_gap = set(ids)     # B kaybolmadan hemen once
        if i == GAP_END + 20:
            after_gap = set(ids)      # B geri geldikten sonra

        for t in tracks:
            if t.id in seen_colors:
                assert seen_colors[t.id] == t.color, (
                    f"HATA: ID {t.id} rengi degisti "
                    f"{seen_colors[t.id]} -> {t.color}")
            else:
                seen_colors[t.id] = t.color
            id_lifetime[t.id] = id_lifetime.get(t.id, 0) + 1

        if args.show or args.save:
            import views
            view, ranked = views.render(frame, mask, tracks, cfg, 0.0,
                                        len(dets), "selftest")
            if args.show:
                cv2.imshow("selftest", view)
                cv2.imshow("mask", mask)
                if cv2.waitKey(30) & 0xFF == ord("q"):
                    break
            if args.save and i in (90, 150):
                import os
                os.makedirs(args.save, exist_ok=True)
                cv2.imwrite(f"{args.save}/kare_{i}_cikti.png", view)
                st = views.build_stages(frame, det, tracks, mask, cfg)
                from main import STAGE_ORDER
                imgs = [st[n] for n in STAGE_ORDER if n in st]
                cv2.imwrite(f"{args.save}/kare_{i}_asamalar.png",
                            views.mosaic(imgs, cols=3, cell_w=380))

    if args.show:
        cv2.destroyAllWindows()

    # ------------------------------------------------------------- rapor
    active = [len(x) for x in per_frame_ids]
    total_ids = len(seen_colors)
    stable_ids = {i: n for i, n in id_lifetime.items() if n >= 10}

    print("=" * 58)
    print("SELFTEST RAPORU")
    print("=" * 58)
    print(f"  Islenen kare              : {len(per_frame_ids)}")
    print(f"  Uretilen toplam ID        : {total_ids}")
    print(f"  10+ kare yasayan ID       : {len(stable_ids)}  {sorted(stable_ids)}")
    print(f"  Ayni anda gorulen max kisi: {max(active) if active else 0}")
    print(f"  Ortalama aktif kisi       : {np.mean(active):.2f}")
    print(f"  Renkler (BGR)             : "
          f"{ {i: seen_colors[i] for i in sorted(stable_ids)} }")

    ok = True
    if len(stable_ids) == 0:
        print("\n  [X] Hic kararli takip olusmadi.")
        ok = False
    elif len(stable_ids) > 4:
        print(f"\n  [X] ID sismesi: {len(stable_ids)} kararli ID (2 bekleniyordu).")
        ok = False
    else:
        print(f"\n  [OK] ID sayisi makul ({len(stable_ids)}).")

    print("  [OK] Tum ID'ler rengini hic degistirmedi.")

    # --- Re-ID kontrolu: B, GAP araliginda kayboldu. Ayni ID ile mi dondu? ---
    kept = before_gap & after_gap
    print(f"  Bosluk oncesi ID'ler      : {sorted(before_gap)}")
    print(f"  Bosluk sonrasi ID'ler     : {sorted(after_gap)}")
    if len(after_gap - before_gap) == 0 and len(kept) >= 1:
        print("  [OK] Re-ID calisti: kaybolan kisi AYNI ID + AYNI renkle dondu.")
    else:
        print(f"  [!] Re-ID iskaladi: yeni ID(ler) {sorted(after_gap - before_gap)}")
        ok = False
    print("=" * 58)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
