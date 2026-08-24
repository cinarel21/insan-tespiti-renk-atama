"""
Bir videoyu bastan sona isleyip ISARETLENMIS cikti videosu yazar.

Ekran gerekmez (main.py pencere acar, bu acmaz) - uzaktan calistirmak,
sonucu paylasmak veya rapora koymak icin.

Calistirma:
    python kaydet.py --source sokak.mp4 --out sokak_sonuc.mp4
    python kaydet.py --source vtest.avi --out vtest_sonuc.mp4 --mode uzak
    python kaydet.py --source vtest.avi --stages     # asama mozaigi videosu
"""

import argparse
import time

import cv2
import numpy as np

import presets
import views
from detector import HybridDetector
from main import STAGE_ORDER, Config
from tracker import Tracker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--mode", default="uzak", choices=list(presets.PRESETS))
    ap.add_argument("--width", type=int, default=None,
                    help="isleme genisligi (varsayilan: videonun kendi genisligi)")
    ap.add_argument("--stages", action="store_true",
                    help="cikti olarak asama mozaigini yaz")
    ap.add_argument("--boxes", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="sadece ilk N kare")
    ap.add_argument("--edge-min", type=float, default=None,
                    help="kenar kaniti bu esigin ALTINDAKI adaylari TAMAMEN eler "
                         "(varsayilan: Config.EDGE_MIN = kapali). Denemeye 0.07 ile basla.")
    ap.add_argument("--no-edge", action="store_true",
                    help="kenar kanitini tamamen kapat (eski davranis, karsilastirma icin)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Video acilamadi: {args.source}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    cfg = presets.apply(Config(), args.mode)
    cfg.PROC_WIDTH = args.width or src_w
    if args.no_edge:
        cfg.EDGE_SCORE = False
    if args.edge_min is not None:
        cfg.EDGE_MIN = args.edge_min

    det = HybridDetector(cfg)
    trk = Tracker(cfg, seed=3)

    out = args.out or (args.source.rsplit(".", 1)[0] + "_sonuc.mp4")
    writer = None

    life, active, times, srcs = {}, [], [], {}
    i = 0
    print(f"Isleniyor: {args.source}  ({src_w}x{src_h}, {total} kare, mod={args.mode})")

    while True:
        ok, raw = cap.read()
        if not ok or (args.limit and i >= args.limit):
            break

        if raw.shape[1] != cfg.PROC_WIDTH:
            s = cfg.PROC_WIDTH / raw.shape[1]
            frame = cv2.resize(raw, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        else:
            frame = raw

        t0 = time.perf_counter()
        dets, mask = det.detect(frame, trusted_boxes=trk.confirmed_boxes())
        tracks = trk.update(dets, frame)
        times.append((time.perf_counter() - t0) * 1000)

        fps_now = 1000.0 / max(np.mean(times[-30:]), 1e-6)
        view, _ = views.render(frame, mask, tracks, cfg, fps_now, len(dets),
                               args.mode, draw_boxes=args.boxes)

        if args.stages:
            st = views.build_stages(frame, det, tracks, mask, cfg)
            view = views.mosaic([st[n] for n in STAGE_ORDER if n in st],
                                cols=3, cell_w=380)

        if writer is None:
            writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps, (view.shape[1], view.shape[0]))
            if not writer.isOpened():
                raise SystemExit("Cikti yazici acilamadi.")
        writer.write(view)

        active.append(len(tracks))
        for d in dets:
            srcs[d.source] = srcs.get(d.source, 0) + 1
        for t in tracks:
            life[t.id] = life.get(t.id, 0) + 1

        i += 1
        if total and i % max(1, total // 10) == 0:
            print(f"  %{100 * i // total}")

    cap.release()
    if writer:
        writer.release()

    stable = sorted(k for k, v in life.items() if v >= 15)
    arr = np.array(times[40:]) if len(times) > 60 else np.array(times)
    print(f"\nYazildi: {out}   ({i} kare)")
    print(f"  Kararli ID (15+ kare) : {len(stable)}")
    print(f"  Ort. es zamanli kisi  : {np.mean(active):.2f}   max: {max(active)}")
    print(f"  Tespit kaynagi        : {srcs}")
    print(f"  Hiz  p50 {np.percentile(arr, 50):.1f} ms   "
          f"p99 {np.percentile(arr, 99):.1f} ms   "
          f"(~{1000 / arr.mean():.0f} FPS)")


if __name__ == "__main__":
    main()
