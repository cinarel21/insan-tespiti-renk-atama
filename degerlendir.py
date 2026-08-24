"""
Sokak videosu uzerinde SAYISAL degerlendirme.

make_video.py hem videoyu hem ground truth kutularini uretir. Bu betik boru
hattini calistirip Precision / Recall / mAP hesaplar ve modlari karsilastirir.

Ayar degisikliklerinin gercekten iyilestirip iyilestirmedigini ancak boyle
anlarsin - goz karari yaniltir.

Calistirma:
    python degerlendir.py
    python degerlendir.py --mode yakin
    python degerlendir.py --save cikti     # ornek kareleri PNG kaydet
"""

import argparse
import json
import time

import cv2
import numpy as np

import presets
import views
from detector import HybridDetector
from main import Config
from metrics import mean_average_precision, summary
from tracker import Tracker


def run(video, gt_path, mode, warmup_skip=40, save=None):
    """Videoyu isle; tespitleri ve takip istatistiklerini topla."""
    with open(gt_path) as fh:
        raw = json.load(fh)
    gts_all = {int(k): [tuple(b) for b in v] for k, v in raw.items()}

    cfg = presets.apply(Config(), mode)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Video acilamadi: {video}")
    cfg.PROC_WIDTH = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    det = HybridDetector(cfg)
    trk = Tracker(cfg, seed=5)

    preds, gts = [], {}
    life, active, times = {}, [], []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        t0 = time.perf_counter()
        dets, mask = det.detect(frame, trusted_boxes=trk.confirmed_boxes())
        tracks = trk.update(dets, frame)
        times.append((time.perf_counter() - t0) * 1000)

        # Isinma karelerini degerlendirmeye KATMA: MOG2 modeli daha oturmamis,
        # oradaki hatalar algoritmayi degil isinmayi olcer.
        if i >= warmup_skip:
            gts[i] = gts_all.get(i, [])
            # Takip edilen kutulari degerlendiriyoruz (kullaniciya gosterilen bunlar)
            for t in tracks:
                preds.append((i, t.as_tuple(), 0.5 + 0.5 * min(t.hits / 30.0, 1.0)))
            active.append(len(tracks))
            for t in tracks:
                life[t.id] = life.get(t.id, 0) + 1

        if save and i in (120, 200, 280):
            view, _ = views.render(frame, mask, tracks, cfg, 0, len(dets), mode)
            for b in gts_all.get(i, []):     # ground truth beyaz kesikli
                views.dashed_rect(view, (int(b[0]), int(b[1])),
                                  (int(b[2]), int(b[3])), (255, 255, 255), 1, 8, 6)
            cv2.imwrite(f"{save}/{mode}_{i}.png", view)
        i += 1
    cap.release()

    stable = sorted(k for k, v in life.items() if v >= 15)
    return dict(preds=preds, gts=gts, stable=stable, life=life,
                active=active, times=np.array(times[warmup_skip:]))


def report(mode, r, n_real):
    s = summary(r["preds"], r["gts"], 0.5)
    m50 = mean_average_precision(r["preds"], r["gts"], [0.5])[0]
    m95, _ = mean_average_precision(r["preds"], r["gts"])

    print(f"\n--- mod: {mode} ---")
    print(f"  Precision  {s['Precision']:.3f}   Recall {s['Recall']:.3f}   "
          f"F1 {s['F1']:.3f}")
    print(f"  TP {s['TP']}   FP {s['FP']}   FN {s['FN']}")
    print(f"  mAP@0.5 {m50:.3f}   mAP@0.5:0.95 {m95:.3f}")
    print(f"  Kararli ID: {len(r['stable'])}  (gercek yaya sayisi: {n_real})")
    print(f"  Ort. aktif kisi: {np.mean(r['active']):.2f}   "
          f"max: {max(r['active'])}")
    print(f"  Hiz: p50 {np.percentile(r['times'], 50):.1f} ms   "
          f"p99 {np.percentile(r['times'], 99):.1f} ms")
    return m50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="sokak.mp4")
    ap.add_argument("--gt", default="sokak_gt.json")
    ap.add_argument("--mode", default=None, help="tek mod calistir")
    ap.add_argument("--save", default=None, help="ornek kareleri bu klasore yaz")
    args = ap.parse_args()

    if args.save:
        import os
        os.makedirs(args.save, exist_ok=True)

    modes = [args.mode] if args.mode else ["uzak", "orta", "yakin"]
    n_real = 5

    print("=" * 66)
    print("SOKAK VIDEOSU DEGERLENDIRMESI")
    print("=" * 66)
    print("  Ground truth ile karsilastirma. IoU >= 0.5 -> dogru tespit.")
    print(f"  Sahnede {n_real} yaya var, ayni anda en fazla 5'i gorunur.")

    scores = {}
    for mode in modes:
        r = run(args.video, args.gt, mode, save=args.save)
        scores[mode] = report(mode, r, n_real)

    print("\n" + "=" * 66)
    best = max(scores, key=scores.get)
    print(f"  En iyi mAP@0.5: '{best}' ({scores[best]:.3f})")
    print("=" * 66)


if __name__ == "__main__":
    main()
