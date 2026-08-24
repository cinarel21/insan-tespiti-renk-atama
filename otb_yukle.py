"""
OTB (Visual Tracker Benchmark) sekanslarini okur ve TAKIP basarimini olcer.

NEDEN PRECISION/RECALL DEGIL
    OTB tek nesne takibi benchmark'idir: videoda birden fazla nesne olsa bile
    dosyada SADECE BIRI etiketlidir. Buna tespit metrigi (precision/recall)
    uygularsan, dogru bulunan ama etiketsiz olan nesneler "false positive" sayilir
    ve skor haksiz yere coker.

    Dogru soru farklidir:
        tespit benchmark'i : "sahnedeki herkesi buldun mu?"
        takip benchmark'i  : "SU hedefi takip edebildin mi?"

    Bu yuzden burada 1. karedeki ground truth kutusuna en cok uyan track secilir
    ve SADECE o izlenir. Diger track'ler degerlendirmeye hic girmez.

NE OLCULUYOR
    Success rate  : IoU'nun esigi astigi karelerin orani
    AUC           : esigi 0'dan 1'e tarayip ortalamasi (esik secimine bagimli degil)
    Merkez hatasi : kutu merkezleri arasi piksel mesafesi
    IoU izi       : kare kare IoU - hedefin hangi karede kaybedildigini gosterir

    Sonuncusu bu proje icin en degerlisi: kisi bir engelin arkasina girdiginde
    track hayatta kaliyor mu, ciktiginda AYNI ID'yi geri aliyor mu? memory bank
    ve re-ID tam bunun icin yazilmisti.

OTB KLASOR YAPISI
    Jogging/
      img/                   0001.jpg, 0002.jpg, ...
      groundtruth_rect.txt   her satir bir kare: x,y,w,h

    Bazi sekanslarda iki hedef vardir (Jogging, Skating2, Human4) ve iki ayri
    dosya bulunur: groundtruth_rect.1.txt / groundtruth_rect.2.txt

Calistirma:
    python otb_yukle.py Jogging                    # sekans ozeti
    python otb_yukle.py Jogging --gt 1 --eval      # 1. hedefi takip et ve olc
    python otb_yukle.py Jogging --eval --save iz.png
"""

import argparse
import glob
import os
import re

import cv2
import numpy as np

from boxes import iou, box_center


# ------------------------------------------------------------------ okuma
def find_gt_files(seq_dir):
    """groundtruth_rect.txt veya groundtruth_rect.N.txt dosyalarini bulur."""
    files = sorted(glob.glob(os.path.join(seq_dir, "groundtruth_rect*.txt")))
    # 'ground_rect.txt' gibi bozuk fazlalik dosyalari OTB dagitiminda vardir
    return [f for f in files if re.search(r"groundtruth_rect(\.\d+)?\.txt$", f)]


def load_gt(path):
    """
    groundtruth_rect.txt -> [(x1, y1, x2, y2), ...]  (kare sirasina gore)

    OTB dosyalarinda ayirici TUTARSIZDIR: bazi sekanslar virgul, bazilari tab,
    bazilari bosluk kullanir. Uctu de kabul ediliyor.

    Ayrica OTB koordinatlari 1-tabanlidir; 0-tabanliya cevriliyor.
    """
    boxes = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = re.split(r"[,\s\t]+", line)
            if len(parts) < 4:
                continue
            x, y, w, h = (float(v) for v in parts[:4])
            boxes.append((x - 1.0, y - 1.0, x - 1.0 + w, y - 1.0 + h))
    return boxes


def find_images(seq_dir):
    img_dir = os.path.join(seq_dir, "img")
    if not os.path.isdir(img_dir):
        raise SystemExit(f"img/ klasoru yok: {img_dir}")
    imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")) +
                  glob.glob(os.path.join(img_dir, "*.png")))
    if not imgs:
        raise SystemExit(f"img/ icinde goruntu yok: {img_dir}")
    return imgs


# ------------------------------------------------------------------ olcum
def success_auc(ious, steps=101):
    """
    Success plot altindaki alan.

    Tek bir esikte "basarili/basarisiz" demek yerine, esigi 0'dan 1'e tarar ve
    her esikte basarili kare oranini hesaplar; sonuc bunlarin ortalamasidir.
    Esik secimine bagimli olmayan tek sayi.
    """
    if not ious:
        return 0.0
    a = np.asarray(ious, dtype=np.float32)
    ths = np.linspace(0, 1, steps)
    return float(np.mean([(a >= t).mean() for t in ths]))


def evaluate(seq_dir, gt_boxes, mode="uzak", iou_thr=0.5, limit=0,
             warmup=None):
    """
    Pipeline'i sekans uzerinde calistirir, 1. karedeki hedefi kilitler ve
    o hedefi kare kare izler.
    """
    import presets
    from detector import HybridDetector
    from main import Config
    from tracker import Tracker

    imgs = find_images(seq_dir)
    n = min(len(imgs), len(gt_boxes))
    if limit:
        n = min(n, limit)

    first = cv2.imread(imgs[0])
    if first is None:
        raise SystemExit(f"Goruntu okunamadi: {imgs[0]}")

    cfg = presets.apply(Config(), mode)
    cfg.PROC_WIDTH = first.shape[1]
    det = HybridDetector(cfg)
    trk = Tracker(cfg, seed=11)

    # Isinma: MOG2 modeli oturana + track onaylanana kadar gecen sure.
    # Bu kareler olcume KATILMAZ - yoksa algoritmayi degil isinmayi olcersin.
    if warmup is None:
        warmup = cfg.WARMUP_FRAMES + cfg.MIN_HITS

    target_id = None
    ious, centers, frames_used = [], [], []

    for i in range(n):
        frame = cv2.imread(imgs[i])
        if frame is None:
            continue

        dets, mask = det.detect(frame, trusted_boxes=trk.confirmed_boxes())
        tracks = trk.update(dets, frame)

        gt = gt_boxes[i]
        # Ground truth'ta 0 alanli kutular "hedef gorunmuyor" demektir; atla.
        if (gt[2] - gt[0]) <= 1 or (gt[3] - gt[1]) <= 1:
            continue
        if i < warmup:
            continue

        # --- Hedefi KILITLE ---
        # Ilk kez yeterince ortusen bir track gorunce onu hedef ilan et ve
        # bir daha degistirme. Her karede yeniden "en iyi ortuseni" secmek
        # olcumu sisirir - takip edemedigin halde basarili gorunursun.
        if target_id is None:
            best, best_iou = None, 0.30
            for t in tracks:
                v = iou(t.as_tuple(), gt)
                if v > best_iou:
                    best, best_iou = t, v
            if best is not None:
                target_id = best.id

        cur = next((t for t in tracks if t.id == target_id), None)
        if cur is None:
            ious.append(0.0)                 # hedef kayip
            centers.append(float("inf"))
        else:
            ious.append(iou(cur.as_tuple(), gt))
            cx, cy = box_center(cur.as_tuple())
            gx, gy = box_center(gt)
            centers.append(float(np.hypot(cx - gx, cy - gy)))
        frames_used.append(i)

    return dict(ious=ious, centers=centers, frames=frames_used,
                target_id=target_id, n=n, iou_thr=iou_thr, warmup=warmup)


# ------------------------------------------------------------------ rapor
def sparkline(ious, frames, width=60):
    """IoU izini terminalde cizer - hedefin nerede kaybedildigi gorunsun."""
    if not ious:
        return
    # ASCII kullaniliyor: Windows konsolu varsayilan olarak cp1252 ile calisir
    # ve Unicode blok karakterlerini (U+2581...) basamayip UnicodeEncodeError verir.
    blocks = " .:-=+*#@"
    step = max(1, len(ious) // width)
    print("  IoU izi (kare kare):")
    line = "".join(blocks[min(8, int(max(0.0, ious[i]) * 8.99))]
                   for i in range(0, len(ious), step))
    print(f"    {line}")
    print(f"    kare {frames[0]} {'-' * max(0, len(line) - 14)} kare {frames[-1]}")
    print("    (bosluk = hedef kayip,  @ = tam ortusme)")

    # Kayip araliklari: IoU'nun 0.1 altina dustugu ardisik bloklar
    lost, start = [], None
    for k, v in enumerate(ious):
        if v < 0.1 and start is None:
            start = k
        elif v >= 0.1 and start is not None:
            lost.append((frames[start], frames[k - 1]))
            start = None
    if start is not None:
        lost.append((frames[start], frames[-1]))

    if lost:
        print("  Hedefin kaybedildigi araliklar:")
        for a, b in lost[:8]:
            geri = "geri kazanildi" if b != frames[-1] else "sonuna kadar kayip"
            print(f"    kare {a:4d} - {b:4d}  ({b - a + 1} kare)  -> {geri}")
    else:
        print("  Hedef hic kaybedilmedi.")


def report(res, seq_name, gt_name):
    ious = res["ious"]
    if not ious:
        print("Degerlendirilecek kare yok.")
        return

    a = np.asarray(ious, dtype=np.float32)
    valid_c = [c for c in res["centers"] if np.isfinite(c)]

    print("=" * 62)
    print(f"OTB takip degerlendirmesi: {seq_name}  ({gt_name})")
    print("=" * 62)
    if res["target_id"] is None:
        print("  [!] Hicbir kareye hedef kilitlenemedi - dedektor bu sekansta")
        print("      hedefi hic bulamamis olabilir. Modu degistirmeyi dene.")
    else:
        print(f"  Kilitlenen track ID : {res['target_id']}")
    print(f"  Degerlendirilen kare : {len(ious)}"
          f"   (ilk {res['warmup']} kare isinma, katilmadi)")
    print()
    print(f"  Success @{res['iou_thr']:.1f}   : {(a >= res['iou_thr']).mean():.3f}"
          "   <- IoU esigi asan karelerin orani")
    print(f"  Success AUC     : {success_auc(ious):.3f}"
          "   <- esikten bagimsiz genel skor")
    print(f"  Ortalama IoU    : {a.mean():.3f}")
    if valid_c:
        print(f"  Merkez hatasi   : {np.mean(valid_c):.1f} px (ortalama)")
    print(f"  Tam kayip kare  : {(a < 0.01).sum()} / {len(ious)}")
    print()
    sparkline(ious, res["frames"])
    print("=" * 62)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq", help="OTB sekans klasoru, orn: Jogging")
    ap.add_argument("--gt", default=None,
                    help="birden fazla hedef varsa hangisi (1, 2, ...)")
    ap.add_argument("--eval", action="store_true", help="pipeline'i calistir ve olc")
    ap.add_argument("--mode", default="uzak")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0, help="sadece ilk N kare")
    ap.add_argument("--warmup", type=int, default=None,
                    help="ilk N kareyi olcume katma (varsayilan: MOG2 isinmasi)")
    args = ap.parse_args()

    gt_files = find_gt_files(args.seq)
    if not gt_files:
        raise SystemExit(
            f"groundtruth_rect.txt bulunamadi: {args.seq}\n"
            "  Sekansi indirip bu klasore cikardin mi? Beklenen yapi:\n"
            f"    {args.seq}/img/0001.jpg ...\n"
            f"    {args.seq}/groundtruth_rect.txt")

    if args.gt:
        want = [f for f in gt_files if f".{args.gt}.txt" in f]
        if not want:
            raise SystemExit(f"--gt {args.gt} icin dosya yok. Mevcut: "
                             f"{[os.path.basename(f) for f in gt_files]}")
        gt_path = want[0]
    else:
        gt_path = gt_files[0]

    gt = load_gt(gt_path)
    imgs = find_images(args.seq)

    print(f"Sekans   : {os.path.basename(os.path.abspath(args.seq))}")
    print(f"Goruntu  : {len(imgs)} kare")
    print(f"GT dosya : {os.path.basename(gt_path)}  ({len(gt)} kutu)")
    if len(gt_files) > 1:
        print(f"  Bu sekansta {len(gt_files)} hedef var: "
              f"{[os.path.basename(f) for f in gt_files]}")
        print("  --gt 1 / --gt 2 ile secebilirsin.")
    if len(imgs) != len(gt):
        print(f"  [!] Kare sayisi ({len(imgs)}) ile kutu sayisi ({len(gt)}) farkli.")
        print("      Bazi OTB sekanslari 1. kareden baslamaz; kucuk olan kullanilacak.")
    print()

    if not args.eval:
        print("Olcum icin --eval ekle.")
        return

    res = evaluate(args.seq, gt, mode=args.mode, iou_thr=args.iou,
                   limit=args.limit, warmup=args.warmup)
    report(res, os.path.basename(os.path.abspath(args.seq)),
           os.path.basename(gt_path))


if __name__ == "__main__":
    main()
