"""
CDnet goruntu dizilerini videoya cevirir - ffmpeg ile.

NEDEN FFMPEG
    Ilk surum her kareyi Python'da cv2.imread ile okuyup cv2.VideoWriter'a
    yaziyordu. Iki sorunu vardi:
      - YAVAS  : her kare Python/numpy'a girip cikiyordu, tek is parcacigi
      - BUYUK  : OpenCV'nin varsayilan mp4v kodegi verimsiz; 1700 kare ~8 MB

    ffmpeg numarali diziyi dogrudan okur, cok is parcacikli calisir ve H.264
    ile kodlar. Ayni sekans genelde 5-10 kat daha kucuk ve cok daha hizli cikar.

FPS NOTU
    CDnet sekanslarinda fps bilgisi YOKTUR (sadece temporalROI.txt var).
    Oynatma hizini sen secersin; 15 izlemek icin rahat bir deger.

Calistirma:
    python video_yap.py dataset/baseline/highway        # tek sekans
    python video_yap.py dataset/baseline                # kategorideki hepsi
    python video_yap.py dataset                         # TUM kategoriler
    python video_yap.py dataset/baseline --gt           # ground truth yan yana
    python video_yap.py dataset --fps 25 --crf 28       # daha hizli / daha kucuk

    # KISA KESIT (uzun sekanstan sadece ilgilendigin bolum):
    python video_yap.py dataset/thermal/park --basla 200 --bitir 400
"""

import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import time


# H.264'un yuv420p bicimi renk bilgisini yari cozunurlukte saklar; bu yuzden
# genislik ve yukseklik CIFT olmak zorundadir. CDnet'te tek sayili boyutlar var
# (ornegin turbulence2 -> 645x315) ve boyle sekanslarda libx264 "Generic error
# in an external library" verip hic kare yazmadan cikar.
# pad, goruntuyu bozmadan gerekirse 1 piksel siyah kenar ekler.
EVEN = "pad=ceil(iw/2)*2:ceil(ih/2)*2"


def ffmpeg_exe():
    """Sistemde ffmpeg varsa onu, yoksa imageio-ffmpeg'in getirdigini kullan."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit(
            "ffmpeg bulunamadi.\n"
            "  Kurmak icin:  pip install imageio-ffmpeg")


def find_sequences(path):
    """Tek sekans, kategori veya tum dataset olabilir."""
    if os.path.isdir(os.path.join(path, "input")):
        return [path]
    if not os.path.isdir(path):
        raise SystemExit(f"Klasor yok: {path}")
    out = []
    for d in sorted(os.listdir(path)):
        p = os.path.join(path, d)
        if not os.path.isdir(p):
            continue
        if os.path.isdir(os.path.join(p, "input")):
            out.append(p)
            continue
        for e in sorted(os.listdir(p)):          # dataset/<kategori>/<sekans>
            q = os.path.join(p, e)
            if os.path.isdir(os.path.join(q, "input")):
                out.append(q)
    return out


def sequence_pattern(folder):
    """
    Klasordeki numarali dosyalari ffmpeg desenine cevirir.

    'in000001.jpg' -> ('in%06d.jpg', 1, 1700)
    Numara genisligi dosya adindan olculur; CDnet 6 hane kullanir ama
    baska setler farkli olabilir.
    """
    files = sorted(glob.glob(os.path.join(folder, "*.jpg")) +
                   glob.glob(os.path.join(folder, "*.png")))
    if not files:
        return None
    name = os.path.basename(files[0])
    m = re.match(r"^(\D*)(\d+)(\.\w+)$", name)
    if not m:
        return None
    prefix, digits, ext = m.groups()
    pattern = f"{prefix}%0{len(digits)}d{ext}"
    return os.path.join(folder, pattern), int(digits), len(files)


def convert(exe, seq_dir, out_path, fps, crf, with_gt, basla=0, bitir=0):
    inp = sequence_pattern(os.path.join(seq_dir, "input"))
    if inp is None:
        print(f"  {os.path.basename(seq_dir):<24} input/ bos, atlandi")
        return None
    in_pat, in_start, n = inp

    # Kare araligi: uzun sekanslardan KISA kesit almak icin.
    # -start_number kacinci dosyadan baslanacagini, -frames:v kac kare
    # yazilacagini soyler. Numaralandirma dosya adindaki sayidir, 0'dan degil
    # sekansin kendi baslangicindan sayilir.
    ilk_kare = in_start + max(0, basla)
    kac = 0
    if bitir > 0:
        kac = max(1, bitir - max(0, basla))
        n = min(n, kac)
    elif basla > 0:
        n = max(0, n - basla)

    cmd = [exe, "-y", "-loglevel", "error",
           "-framerate", str(fps), "-start_number", str(ilk_kare), "-i", in_pat]

    if with_gt:
        gt = sequence_pattern(os.path.join(seq_dir, "groundtruth"))
        if gt is None:
            print(f"  {os.path.basename(seq_dir):<24} groundtruth/ yok, GT'siz")
            with_gt = False
        else:
            gt_pat, gt_start, _ = gt
            cmd += ["-framerate", str(fps), "-start_number", str(gt_start),
                    "-i", gt_pat,
                    # GT tek kanalli; hstack icin ikisini de ayni piksel
                    # bicimine getirmek gerekiyor. Sonda EVEN ile cift boyuta cek.
                    "-filter_complex",
                    f"[1:v]format=yuv420p[g];[0:v][g]hstack=inputs=2,{EVEN}"]

    if not with_gt:
        cmd += ["-vf", EVEN]

    cmd += ["-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast",
            # yuv420p olmazsa bazi oynaticilar (ve PowerPoint) dosyayi acmaz
            "-pix_fmt", "yuv420p"]
    if kac > 0:
        cmd += ["-frames:v", str(kac)]
    cmd += [out_path]

    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0

    if r.returncode != 0 or not os.path.exists(out_path):
        print(f"  {os.path.basename(seq_dir):<24} HATA: "
              f"{(r.stderr or '').strip().splitlines()[-1] if r.stderr else 'bilinmiyor'}")
        return None

    mb = os.path.getsize(out_path) / 1e6
    print(f"  {os.path.basename(out_path):<38}{n:>6} kare "
          f"{n/fps:>6.1f} sn {mb:>7.1f} MB {dt:>6.1f} sn'de", flush=True)
    return mb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="sekans / kategori / dataset klasoru")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--crf", type=int, default=23,
                    help="kalite: kucuk = daha iyi ve buyuk (18-28 makul)")
    ap.add_argument("--gt", action="store_true", help="ground truth'u yan yana koy")
    ap.add_argument("--basla", type=int, default=0,
                    help="kacinci kareden baslasin (0 = bastan)")
    ap.add_argument("--bitir", type=int, default=0,
                    help="kacinci karede bitsin (0 = sonuna kadar)")
    ap.add_argument("--hedef", default="videolar")
    args = ap.parse_args()

    exe = ffmpeg_exe()
    seqs = find_sequences(args.path)
    if not seqs:
        raise SystemExit(f"Sekans bulunamadi: {args.path}")

    os.makedirs(args.hedef, exist_ok=True)
    free = shutil.disk_usage(os.path.abspath(args.hedef)).free

    print(f"ffmpeg  : {os.path.basename(exe)}")
    print(f"Sekans  : {len(seqs)}   fps {args.fps}   crf {args.crf}"
          f"{'   + ground truth' if args.gt else ''}")
    print(f"Bos yer : {free/1e9:.1f} GB")
    print(f"Hedef   : {args.hedef}/\n")

    total, ok = 0.0, 0
    t0 = time.perf_counter()
    for s in seqs:
        s = s.rstrip("/\\")
        cat = os.path.basename(os.path.dirname(s))
        name = os.path.basename(s)
        # Dosya adi HER ZAMAN "<kategori>_<sekans>" olsun. Onceki surumde
        # kategori, verilen yolun son parcasiyla ayniysa onek atlaniyordu; bu
        # yuzden "python video_yap.py dataset/nightVideos" cagrisinda dosyalar
        # oneksiz cikip digerlerinden farkli adlaniyordu.
        stem = f"{cat}_{name}" if cat and cat != "dataset" else name
        kesit = f"_{args.basla}-{args.bitir}" if (args.basla or args.bitir) else ""
        out = os.path.join(args.hedef,
                           f"{stem}{kesit}{'_gt' if args.gt else ''}.mp4")
        mb = convert(exe, s, out, args.fps, args.crf, args.gt,
                     args.basla, args.bitir)
        if mb is not None:
            total += mb
            ok += 1

    dt = time.perf_counter() - t0
    print(f"\n{ok}/{len(seqs)} sekans -> {args.hedef}/")
    print(f"Toplam {total:.0f} MB   sure {dt/60:.1f} dakika")


if __name__ == "__main__":
    main()
