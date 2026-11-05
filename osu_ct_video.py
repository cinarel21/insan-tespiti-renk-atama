"""
OTCBVS Dataset 03 (OSU Color-Thermal) -> ayri ayri + yan yana videolar.

KLASOR YAPISI
    1a, 2a ... 6a  -> TERMAL
    1b, 2b ... 6b  -> RENKLI (color)

NUMARALANDIRMA TUZAGI
    Kare numaralari 2'ser artar ve iki kamera IC ICE numaralanmistir:
        termal : img_00001, img_00003, img_00005 ...   (tek sayilar)
        renkli : img_00000, img_00002, img_00004 ...   (cift sayilar)
    Yani ayni ana ait cift, dosya adina gore DEGIL, SIRA konumuna gore
    eslesir: i'inci termal <-> i'inci renkli.
    (Bazi sekanslarda birinde 1 kare fazla var - fazlalik atilir.)

Calistirma:
    python osu_ct_video.py "C:/.../otcbvs/dataset3" --hedef "C:/.../dataset3_videos"
    python osu_ct_video.py <kok> --fps 20 --sadece-esli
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


def kareler(klasor):
    return [os.path.join(klasor, a) for a in
            sorted(a for a in os.listdir(klasor)
                   if a.lower().endswith((".bmp", ".jpg", ".png")))]


def yaz(exe, uretici, w, h, cikti, fps, crf):
    """uretici: kare (BGR ndarray) veren jeneratör."""
    p = subprocess.Popen(
        [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast",
         "-pix_fmt", "yuv420p", cikti],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    n = 0
    try:
        for kare in uretici:
            p.stdin.write(kare.tobytes())
            n += 1
        p.stdin.close()
    except (BrokenPipeError, OSError) as e:
        p.kill()
        return None, f"boru hatasi: {e}"
    hata = p.stderr.read().decode("utf-8", "ignore")
    p.wait()
    if p.returncode != 0 or not os.path.exists(cikti):
        return None, (hata.strip().splitlines() or ["bilinmeyen hata"])[-1]
    return n, None


def cift_boyut(w, h):
    return w + w % 2, h + h % 2


def baslik(img, metin):
    cv2.rectangle(img, (0, 0), (img.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(img, metin, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kok", help="dataset3 klasoru (icinde 1a,1b,...6a,6b)")
    ap.add_argument("--hedef", required=True)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--crf", type=int, default=21)
    ap.add_argument("--sadece-esli", action="store_true")
    ap.add_argument("--sadece-tekil", action="store_true")
    args = ap.parse_args()

    exe = ffmpeg_bul()
    os.makedirs(args.hedef, exist_ok=True)

    klasorler = sorted(d for d in os.listdir(args.kok)
                       if re.match(r"^\d+[ab]$", d)
                       and os.path.isdir(os.path.join(args.kok, d)))
    if not klasorler:
        raise SystemExit(f"1a/1b bicimli klasor bulunamadi: {args.kok}")

    diziler = sorted({d[:-1] for d in klasorler}, key=int)
    print(f"{len(diziler)} sekans   fps {args.fps}   -> {args.hedef}\n")

    # ---------------------------------------------------- tekil videolar
    if not args.sadece_esli:
        print("TEKIL (a = termal, b = renkli)")
        for d in klasorler:
            yol = os.path.join(args.kok, d)
            ks = kareler(yol)
            if not ks:
                print(f"  {d:<6} goruntu yok"); continue
            ilk = cv2.imread(ks[0])
            w, h = cift_boyut(ilk.shape[1], ilk.shape[0])
            tur = "termal" if d.endswith("a") else "renkli"
            cikti = os.path.join(args.hedef, f"ds3_{d}_{tur}.mp4")

            def uret(ks=ks, w=w, h=h):
                for y in ks:
                    im = cv2.imread(y)
                    if im is None:
                        continue
                    if im.shape[1] != w or im.shape[0] != h:
                        t = np.zeros((h, w, 3), np.uint8)
                        t[:im.shape[0], :im.shape[1]] = im[:h, :w]
                        im = t
                    yield im

            n, hata = yaz(exe, uret(), w, h, cikti, args.fps, args.crf)
            if hata:
                print(f"  {d:<6} HATA: {hata}")
            else:
                print(f"  {os.path.basename(cikti):<26}{n:>5} kare  "
                      f"{n/args.fps:>6.1f} sn  {os.path.getsize(cikti)/1e6:>6.1f} MB")

    # ---------------------------------------------------- esli videolar
    if not args.sadece_tekil:
        print("\nESLI (termal | renkli yan yana)")
        for s in diziler:
            ta = os.path.join(args.kok, f"{s}a")
            tb = os.path.join(args.kok, f"{s}b")
            if not (os.path.isdir(ta) and os.path.isdir(tb)):
                print(f"  {s:<6} a/b cifti eksik, atlandi"); continue
            ka, kb = kareler(ta), kareler(tb)
            n_ortak = min(len(ka), len(kb))
            if len(ka) != len(kb):
                print(f"  {s:<6} not: a={len(ka)} b={len(kb)}, "
                      f"{n_ortak} karede eslestirildi")
            ka, kb = ka[:n_ortak], kb[:n_ortak]

            ilk = cv2.imread(ka[0])
            ih, iw = ilk.shape[:2]
            W, H = cift_boyut(iw * 2, ih)
            cikti = os.path.join(args.hedef, f"ds3_{s}_esli.mp4")

            def uret(ka=ka, kb=kb, iw=iw, ih=ih, W=W, H=H):
                for ya, yb in zip(ka, kb):
                    a, b = cv2.imread(ya), cv2.imread(yb)
                    if a is None or b is None:
                        continue
                    if b.shape[:2] != (ih, iw):
                        b = cv2.resize(b, (iw, ih), interpolation=cv2.INTER_AREA)
                    kare = np.hstack([baslik(a.copy(), "TERMAL"),
                                      baslik(b.copy(), "RENKLI")])
                    if kare.shape[1] != W or kare.shape[0] != H:
                        t = np.zeros((H, W, 3), np.uint8)
                        t[:kare.shape[0], :kare.shape[1]] = kare[:H, :W]
                        kare = t
                    yield kare

            n, hata = yaz(exe, uret(), W, H, cikti, args.fps, args.crf)
            if hata:
                print(f"  {s:<6} HATA: {hata}")
            else:
                print(f"  {os.path.basename(cikti):<26}{n:>5} kare  "
                      f"{n/args.fps:>6.1f} sn  {os.path.getsize(cikti)/1e6:>6.1f} MB")


if __name__ == "__main__":
    main()
