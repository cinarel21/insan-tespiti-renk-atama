"""
OTCBVS Dataset 01 (OSU Thermal Pedestrian) -> video, ground truth kutulariyla.

NEDEN
    Sitedeki readGroundTruth.m MATLAB betigi kareleri tek tek gosterir.
    Ayni isi Python'da yapip VIDEO uretiyoruz - MATLAB gerekmez, sonucu
    paylasabilirsin.

GROUND TRUTH BICIMI (groundTruth.txt)
    % yorum satirlari
    31                                  <- kare sayisi
    img_00001.bmp 5 (1 88 22 116) ...   <- dosya, kutu sayisi, (solUstX solUstY sagAltX sagAltY)

DIKKAT
    Koleksiyonlar KISA: 24-31 kare. 15 fps'te ~2 saniye. Bunlar surekli video
    degil, orneklenmis kareler. Yavas izlemek icin dusuk fps kullan (--fps 5).

Calistirma:
    python osu_video.py "C:/.../staj/otcbvs"
    python osu_video.py <klasor> --fps 5 --kutusuz
"""

import argparse
import os
import re
import shutil
import subprocess

import cv2
import numpy as np


def ffmpeg_bul():
    y = shutil.which("ffmpeg")
    if y:
        return y
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def gt_oku(yol):
    """groundTruth.txt -> {dosya_adi: [(x1,y1,x2,y2), ...]}"""
    if not os.path.exists(yol):
        return {}
    with open(yol, encoding="utf-8", errors="ignore") as f:
        satirlar = [l.rstrip("\n") for l in f]

    out = {}
    for l in satirlar:
        if l.startswith("%") or not l.strip():
            continue
        m = re.match(r"^(\S+\.\w+)\s+(\d+)(.*)$", l.strip())
        if not m:
            continue                      # kare sayisi satiri
        ad = m.group(1)
        kutular = [tuple(int(v) for v in k.split())
                   for k in re.findall(r"\(([^)]+)\)", m.group(3))]
        out[ad] = [k for k in kutular if len(k) == 4]
    return out


def koleksiyon_isle(exe, klasor, cikti, fps, crf, kutu_ciz):
    resimler = sorted(a for a in os.listdir(klasor)
                      if a.lower().endswith((".bmp", ".jpg", ".png")))
    if not resimler:
        return None, "goruntu yok"
    gt = gt_oku(os.path.join(klasor, "groundTruth.txt")) if kutu_ciz else {}

    ilk = cv2.imread(os.path.join(klasor, resimler[0]))
    if ilk is None:
        return None, "ilk kare okunamadi"
    h, w = ilk.shape[:2]
    w, h = w + w % 2, h + h % 2

    p = subprocess.Popen(
        [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast",
         "-pix_fmt", "yuv420p", cikti],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    yazilan, toplam_kutu = 0, 0
    for ad in resimler:
        img = cv2.imread(os.path.join(klasor, ad))
        if img is None:
            continue
        if img.shape[0] != h or img.shape[1] != w:
            t = np.zeros((h, w, 3), np.uint8)
            t[:img.shape[0], :img.shape[1]] = img[:h, :w]
            img = t
        for (x1, y1, x2, y2) in gt.get(ad, []):
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 235, 255), 1)
            toplam_kutu += 1
        p.stdin.write(img.tobytes())
        yazilan += 1

    p.stdin.close()
    hata = p.stderr.read().decode("utf-8", "ignore")
    p.wait()
    if p.returncode != 0 or not os.path.exists(cikti):
        return None, (hata.strip().splitlines() or ["bilinmeyen hata"])[-1]
    return (yazilan, toplam_kutu), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kok", help="Dataset 01 klasoru (icinde 00001..00010)")
    ap.add_argument("--fps", type=int, default=5,
                    help="koleksiyonlar cok kisa; dusuk fps izlemeyi kolaylastirir")
    ap.add_argument("--crf", type=int, default=20)
    ap.add_argument("--hedef", default="osu_videolar")
    ap.add_argument("--kutusuz", action="store_true", help="ground truth cizme")
    args = ap.parse_args()

    exe = ffmpeg_bul()
    koleksiyonlar = sorted(
        d for d in os.listdir(args.kok)
        if os.path.isdir(os.path.join(args.kok, d)) and re.match(r"^\d+$", d))
    if not koleksiyonlar:
        raise SystemExit(f"Numarali koleksiyon klasoru bulunamadi: {args.kok}")

    os.makedirs(args.hedef, exist_ok=True)
    print(f"{len(koleksiyonlar)} koleksiyon   fps {args.fps}"
          f"{'' if args.kutusuz else '   + ground truth kutulari'}\n")

    for d in koleksiyonlar:
        yol = os.path.join(args.kok, d)
        cikti = os.path.join(args.hedef,
                             f"osu_{d}{'' if args.kutusuz else '_gt'}.mp4")
        r, hata = koleksiyon_isle(exe, yol, cikti, args.fps, args.crf,
                                  not args.kutusuz)
        if hata:
            print(f"  {d:<8} HATA: {hata}")
            continue
        n, kutu = r
        print(f"  {d:<8}{n:>4} kare  {n/args.fps:>5.1f} sn  "
              f"{os.path.getsize(cikti)/1e6:>5.2f} MB   {kutu} kutu")

    print(f"\n-> {args.hedef}/")


if __name__ == "__main__":
    main()
