"""
FLIR ADAS v2 kare klasorunu AYRI AYRI videolara cevirir.

NEDEN AYRI BIR BETIK
    FLIR'in 'data/' klasorunde BIRDEN FAZLA videonun kareleri KARISIK durur:
        video-<VIDEOID>-frame-<NUMARA>-<RASTGELE>.jpg
    Hepsini tek klasor sayip cevirirsen 8 farkli sahne arka arkaya yapisir.
    Bu betik once VIDEOID'ye gore gruplar, sonra her grubu ayri mp4 yapar.

KARE BOSLUKLARI
    Bazi videolarda kare numaralari ardisik degil (FLIR bazi kareleri
    ayiklamis). Bu videolar oynatilirken SICRAR. Betik bunu tespit edip
    uyarir; --sadece-kesintisiz ile boyle olanlari atlayabilirsin.

FPS
    FLIR dogrulama videolari 30 fps cekilmis - varsayilan bu.
    (CDnet'te fps bilgisi yoktu, orada hizi biz seciyorduk.)

Calistirma:
    python flir_video.py "C:/.../FLIR_ADAS_v2/video_thermal_test/data"
    python flir_video.py <klasor> --sadece-kesintisiz
    python flir_video.py <klasor> --en-az 300 --hedef flir_videolar
"""

import argparse
import collections
import os
import re
import shutil
import subprocess
import time

DESEN = re.compile(r"video-([^-]+)-frame-(\d+)-")


def ffmpeg_bul():
    y = shutil.which("ffmpeg")
    if y:
        return y
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def gruplari_cikar(klasor):
    """Dosyalari VIDEOID'ye gore gruplar. Donen: {id: [(kare_no, yol), ...]}"""
    g = collections.defaultdict(list)
    for ad in os.listdir(klasor):
        if not ad.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        m = DESEN.match(ad)
        if m:
            g[m.group(1)].append((int(m.group(2)), os.path.join(klasor, ad)))
    for k in g:
        g[k].sort()
    return g


def videoya_cevir(exe, kareler, cikti, fps, crf):
    """
    Kare listesini videoya cevirir.

    Dosya adlarindaki rastgele son ek yuzunden ffmpeg'e DESEN veremiyoruz
    (video-X-frame-000745-L6K5SC6fYjHNC8uff.jpg). concat de formatlar/boyutlar
    arasinda sessizce kare dusurdugu icin guvenilmez. Bu yuzden kareleri
    Python'da okuyup ffmpeg'e HAM veri olarak boruluyoruz: kac kare yazarsan
    videoda tam o kadar kare olur.
    """
    import cv2
    import numpy as np

    ilk = cv2.imread(kareler[0][1])
    if ilk is None:
        return None, "ilk kare okunamadi"
    h, w = ilk.shape[:2]
    w, h = w + w % 2, h + h % 2      # H.264 cift boyut ister

    p = subprocess.Popen(
        [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast",
         "-pix_fmt", "yuv420p", cikti],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    yazilan = 0
    try:
        for _, yol in kareler:
            img = cv2.imread(yol)
            if img is None:
                continue                       # bozuk kareyi atla
            if img.shape[0] != h or img.shape[1] != w:
                tuval = np.zeros((h, w, 3), np.uint8)
                tuval[:img.shape[0], :img.shape[1]] = img[:h, :w]
                img = tuval
            p.stdin.write(img.tobytes())
            yazilan += 1
        p.stdin.close()
    except (BrokenPipeError, OSError) as e:
        p.kill()
        return None, f"boru hatasi: {e}"

    hata = p.stderr.read().decode("utf-8", "ignore")
    p.wait()
    if p.returncode != 0 or not os.path.exists(cikti):
        son = hata.strip().splitlines()
        return None, son[-1] if son else "bilinmeyen hata"
    return yazilan, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("klasor", help="FLIR .../data klasoru")
    ap.add_argument("--fps", type=int, default=30, help="FLIR dogrulama videolari 30 fps")
    ap.add_argument("--crf", type=int, default=20)
    ap.add_argument("--hedef", default="flir_videolar")
    ap.add_argument("--en-az", type=int, default=60,
                    help="bu kadar kareden az olan gruplari atla")
    ap.add_argument("--sadece-kesintisiz", action="store_true",
                    help="kare boslugu olan videolari uretme")
    args = ap.parse_args()

    exe = ffmpeg_bul()
    gruplar = gruplari_cikar(args.klasor)
    if not gruplar:
        raise SystemExit(
            f"'video-<ID>-frame-<N>-...' bicimli dosya bulunamadi: {args.klasor}")

    os.makedirs(args.hedef, exist_ok=True)
    print(f"{sum(len(v) for v in gruplar.values())} kare, {len(gruplar)} ayri video")
    print(f"fps {args.fps}   crf {args.crf}   hedef: {args.hedef}/\n")

    toplam_mb, uretilen = 0.0, 0
    t0 = time.perf_counter()
    for vid, kareler in sorted(gruplar.items(), key=lambda x: -len(x[1])):
        n = len(kareler)
        if n < args.en_az:
            print(f"  {vid:<20} {n:>5} kare  - cok kisa, atlandi")
            continue

        aralik = kareler[-1][0] - kareler[0][0] + 1
        bosluk = aralik - n
        if bosluk and args.sadece_kesintisiz:
            print(f"  {vid:<20} {n:>5} kare  - {bosluk} kare bosluk, atlandi")
            continue

        cikti = os.path.join(args.hedef, f"flir_{vid}.mp4")
        yazilan, hata = videoya_cevir(exe, kareler, cikti, args.fps, args.crf)
        if hata:
            print(f"  {vid:<20} HATA: {hata}")
            continue

        mb = os.path.getsize(cikti) / 1e6
        toplam_mb += mb
        uretilen += 1
        not_ = f"  ({bosluk} kare bosluk - oynarken sicrar)" if bosluk else ""
        print(f"  {vid:<20} {yazilan:>5} kare  {yazilan/args.fps:>5.1f} sn  "
              f"{mb:>6.1f} MB{not_}")

    print(f"\n{uretilen} video -> {args.hedef}/")
    print(f"Toplam {toplam_mb:.0f} MB   sure {(time.perf_counter()-t0)/60:.1f} dakika")


if __name__ == "__main__":
    main()
