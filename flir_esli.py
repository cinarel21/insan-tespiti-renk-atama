"""
FLIR termal + RGB karelerini YAN YANA tek videoda birlestirir.

NEDEN
    FLIR iki kamerayi zaman-senkron calistirmis: her termal karenin ayni anda
    cekilmis bir RGB esi var. Yan yana koyunca "termal neyi gosteriyor, normal
    kamera neyi kaciriyor" tek bakista gorulur - ozellikle gece.

ESLESTIRME
    Klasorlerdeki video ID'leri FARKLI (termal ZAtDSNuZZjkZFvMAo <-> rgb
    RMxN6a4CcCeLGu4tA). Ama kare SAYILARI ve kare NUMARA araliklari birebir
    ayni. Bu betik gruplari (kare_sayisi, ilk_kare, son_kare) imzasina gore
    eslestirir - ID'lere guvenmez.

COZUNURLUK
    Termal 640x512, RGB 1224x1024 - farkli. RGB, termalin yuksekligine
    olceklenir; en-boy orani korunur.

Calistirma:
    python flir_esli.py <termal_data> <rgb_data>
    python flir_esli.py <termal_data> <rgb_data> --sadece-kesintisiz
"""

import argparse
import collections
import os
import re
import shutil
import subprocess
import time

import cv2
import numpy as np

DESEN = re.compile(r"video-([^-]+)-frame-(\d+)-")


def ffmpeg_bul():
    y = shutil.which("ffmpeg")
    if y:
        return y
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def gruplar(klasor):
    g = collections.defaultdict(list)
    for ad in os.listdir(klasor):
        m = DESEN.match(ad)
        if m and ad.lower().endswith((".jpg", ".jpeg", ".png")):
            g[m.group(1)].append((int(m.group(2)), os.path.join(klasor, ad)))
    for k in g:
        g[k].sort()
    return g


def imza(kareler):
    """(kare sayisi, ilk kare no, son kare no) - iki klasoru eslestirmenin anahtari."""
    return (len(kareler), kareler[0][0], kareler[-1][0])


def baslik(img, metin):
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(img, metin, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("termal", help="video_thermal_test/data")
    ap.add_argument("rgb", help="video_rgb_test/data")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--crf", type=int, default=22)
    ap.add_argument("--hedef", default="flir_esli")
    ap.add_argument("--sadece-kesintisiz", action="store_true")
    args = ap.parse_args()

    exe = ffmpeg_bul()
    T, R = gruplar(args.termal), gruplar(args.rgb)
    r_imza = {imza(v): (k, v) for k, v in R.items()}

    os.makedirs(args.hedef, exist_ok=True)
    print(f"termal {len(T)} video, rgb {len(R)} video   fps {args.fps}\n")

    uretilen, toplam = 0, 0.0
    t0 = time.perf_counter()
    for tid, tk in sorted(T.items(), key=lambda x: -len(x[1])):
        es = r_imza.get(imza(tk))
        if es is None:
            print(f"  {tid:<20} rgb esi bulunamadi, atlandi")
            continue
        rid, rk = es

        bosluk = (tk[-1][0] - tk[0][0] + 1) - len(tk)
        if bosluk and args.sadece_kesintisiz:
            print(f"  {tid:<20} {bosluk} kare bosluk, atlandi")
            continue

        ilk_t = cv2.imread(tk[0][1])
        h = ilk_t.shape[0]
        tw = ilk_t.shape[1]
        ilk_r = cv2.imread(rk[0][1])
        rw = int(ilk_r.shape[1] * h / ilk_r.shape[0])      # RGB'yi termal yuksekligine cek
        W, H = tw + rw, h
        W, H = W + W % 2, H + H % 2

        cikti = os.path.join(args.hedef, f"esli_{tid}.mp4")
        p = subprocess.Popen(
            [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{W}x{H}", "-r", str(args.fps), "-i", "-",
             "-c:v", "libx264", "-crf", str(args.crf), "-preset", "veryfast",
             "-pix_fmt", "yuv420p", cikti],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        yazilan = 0
        for (_, ty), (_, ry) in zip(tk, rk):
            a, b = cv2.imread(ty), cv2.imread(ry)
            if a is None or b is None:
                continue
            b = cv2.resize(b, (rw, h), interpolation=cv2.INTER_AREA)
            kare = np.hstack([baslik(a.copy(), "TERMAL"),
                              baslik(b, "RGB (normal kamera)")])
            if kare.shape[1] != W or kare.shape[0] != H:
                tuval = np.zeros((H, W, 3), np.uint8)
                tuval[:kare.shape[0], :kare.shape[1]] = kare[:H, :W]
                kare = tuval
            p.stdin.write(kare.tobytes())
            yazilan += 1

        p.stdin.close()
        hata = p.stderr.read().decode("utf-8", "ignore")
        p.wait()
        if p.returncode != 0:
            print(f"  {tid:<20} HATA: {(hata.strip().splitlines() or ['?'])[-1]}")
            continue

        mb = os.path.getsize(cikti) / 1e6
        toplam += mb; uretilen += 1
        not_ = "  (kare boslugu var)" if bosluk else ""
        print(f"  esli_{tid}.mp4  {yazilan:>5} kare  {yazilan/args.fps:>5.1f} sn  "
              f"{mb:>6.1f} MB{not_}")

    print(f"\n{uretilen} video -> {args.hedef}/   toplam {toplam:.0f} MB   "
          f"{(time.perf_counter()-t0)/60:.1f} dakika")


if __name__ == "__main__":
    main()
