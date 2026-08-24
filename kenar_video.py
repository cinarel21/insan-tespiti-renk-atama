"""
Kenar operatorlerini ve kenar kanitinin etkisini VIDEO olarak karsilastirir.

Iki mod var:

  --mod operator    girdi | Sobel | Frei-Chen
                    Iki operatorun ayni sahnede ne gordugunu yan yana gosterir.
                    Sobel'in kontrastla nasil sistigini, Frei-Chen'in golge ve
                    zemin dokusuna nasil tepkisiz kaldigini burada gorursun.

  --mod tespit      kenar kaniti KAPALI | ACIK
                    Ayni karede eski (sabit skor) ve yeni (kenar kanitli) skorlar.
                    Kutularin ustundeki sayilar skordur; renk skora gore
                    kirmizi (dusuk) -> yesil (yuksek) degisir.

Calistirma:
    python kenar_video.py dataset/baseline/pedestrians --mod operator
    python kenar_video.py dataset/shadow/peopleInShade --mod tespit --fps 12
"""

import argparse
import glob
import os
import subprocess

import cv2
import numpy as np

import cdnet_yukle as cd
import edges
import presets
from detector import HybridDetector
from main import Config


def ffmpeg_bul():
    import shutil
    y = shutil.which("ffmpeg")
    if y:
        return y
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def cdnet_cfg(mode, ilk, edge_score):
    """CDnet kareleri kucuk; esikleri kare alanina gore olcekle."""
    cfg = presets.apply(Config(), mode)
    olcek = (ilk.shape[0] * ilk.shape[1]) / (640 * 480)
    cfg.MIN_AREA = max(120, int(1800 * olcek))
    cfg.MIN_HEIGHT = max(12, int(60 * ilk.shape[0] / 480))
    cfg.MIN_ASPECT, cfg.MAX_ASPECT = 0.10, 1.60
    cfg.EDGE_SCORE = edge_score
    return cfg


def baslik(img, metin, renk=(255, 255, 255)):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(out, metin, (7, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                renk, 1, cv2.LINE_AA)
    return out


def isi_haritasi(e):
    """0..1 kenar haritasini renkli goster - farklar duz gride kaybolmasin."""
    return cv2.applyColorMap((np.clip(e, 0, 1) * 255).astype(np.uint8),
                             cv2.COLORMAP_INFERNO)


def skor_rengi(s):
    """Dusuk skor kirmizi, yuksek skor yesil."""
    t = float(np.clip((s - 0.30) / 0.45, 0, 1))
    return (60, int(60 + 170 * t), int(230 - 170 * t))


def kutulari_ciz(img, dets):
    out = img.copy()
    for d in dets:
        x1, y1, x2, y2 = [int(v) for v in d.box]
        c = skor_rengi(d.score)
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 2)
        # Metni panelin ICINDE tut: kutu sag kenardaysa yazi tasip kesiliyordu
        # ("0.67" yerine "0." goruluyordu).
        tw = 34
        tx = min(max(2, x1), out.shape[1] - tw)
        ty = max(13, y1 - 4)
        cv2.putText(out, f"{d.score:.2f}", (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, c, 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq")
    ap.add_argument("--mod", default="operator", choices=["operator", "tespit"])
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--limit", type=int, default=600)
    ap.add_argument("--mode", default="uzak")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    inp = sorted(glob.glob(os.path.join(args.seq, "input", "*.jpg")))
    if not inp:
        raise SystemExit(f"input/ bulunamadi: {args.seq}")
    ilk = cv2.imread(inp[0])
    t0, t1 = cd.read_temporal_roi(args.seq, len(inp))

    ad = os.path.basename(args.seq.rstrip("/\\"))
    out = args.out or f"kenar_{args.mod}_{ad}.mp4"

    # tespit modunda IKI dedektor: biri kanit kapali, biri acik.
    # MOG2 belirlenimci oldugu icin ikisi de ayni maskeyi uretir - fark
    # sadece skorlardan gelir.
    if args.mod == "tespit":
        d_kapali = HybridDetector(cdnet_cfg(args.mode, ilk, False), enable_hog=False)
        d_acik = HybridDetector(cdnet_cfg(args.mode, ilk, True), enable_hog=False)
        panel_sayisi = 2
    else:
        panel_sayisi = 3

    h, w = ilk.shape[:2]
    W, H = w * panel_sayisi, h
    W, H = W + W % 2, H + H % 2

    exe = ffmpeg_bul()
    p = subprocess.Popen(
        [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{W}x{H}", "-r", str(args.fps), "-i", "-",
         "-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
         "-pix_fmt", "yuv420p", out],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    yazilan = 0
    for i, fp in enumerate(inp, start=1):
        if i > min(t1, args.limit):
            break
        frame = cv2.imread(fp)
        if frame is None:
            continue

        if args.mod == "operator":
            sb = edges.sobel(frame, normalize="local")   # gorsellestirme icin
            fc = edges.frei_chen(frame)
            kare = np.hstack([
                baslik(frame, "girdi"),
                baslik(isi_haritasi(sb), "Sobel  (kontrastla olceklenir)"),
                baslik(isi_haritasi(fc), "Frei-Chen  (0-1, kontrasttan bagimsiz)"),
            ])
        else:
            d_kapali.motion_mask(frame)
            d_acik.motion_mask(frame)
            if i < t0:
                continue
            a, _ = d_kapali.detect(frame)
            b, _ = d_acik.detect(frame)
            kare = np.hstack([
                baslik(kutulari_ciz(frame, a), "kenar kaniti KAPALI (sabit skor)"),
                baslik(kutulari_ciz(frame, b), "kenar kaniti ACIK"),
            ])

        if kare.shape[1] != W or kare.shape[0] != H:
            tuval = np.zeros((H, W, 3), np.uint8)
            tuval[:kare.shape[0], :kare.shape[1]] = kare
            kare = tuval

        p.stdin.write(kare.tobytes())
        yazilan += 1

    p.stdin.close()
    hata = p.stderr.read().decode("utf-8", "ignore")
    p.wait()

    if p.returncode != 0 or not os.path.exists(out):
        raise SystemExit("ffmpeg hatasi: " + (hata.strip().splitlines() or ["?"])[-1])

    mb = os.path.getsize(out) / 1e6
    print(f"  {out:<40}{yazilan:>5} kare  {yazilan/args.fps:>6.1f} sn  {mb:>6.1f} MB")


if __name__ == "__main__":
    main()
