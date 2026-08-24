"""
mAP (mean Average Precision) olcumu - kutu seviyesinde.

NEDEN AYRI BIR DOSYA
    cdnet_yukle.py PIKSEL seviyesinde olcer (F1, PWC). Bu iyi bir olcu ama
    tespit kalitesinin bir yonunu HIC gormez: SIRALAMA. Dedektor "burada
    %90 eminim, surada %30" diyebiliyorsa, iyi bir dedektor dogrulari
    yanlislarin USTUNE koyar. mAP tam olarak bunu olcer.

    Bu yuzden mAP, kenar kanitinin (edges.py) ise yarayip yaramadigini
    gosterecek dogru olcu: kanit skorlari duzeltiyorsa mAP yukselmeli.

KUTU GROUND TRUTH SORUNU
    CDnet'in ground truth'u MASKE, kutu degil. Kutulari maskeden baglantili
    bilesenlerle cikariyoruz. BU YAKLASIKTIR:
      - Yan yana / temas eden iki kisi TEK kutuya birlesir
      - Bir kisi engel arkasinda bolunurse IKI kutu olur
    Gercek kutu ground truth'u icin MOT17 gerekir (mot_yukle.py).
    Buradaki sayilari mutlak dogru degil, KARSILASTIRMA icin kullan:
    "kenar kaniti acikken mi kapaliyken mi daha yuksek?"

AP NASIL HESAPLANIR
    1. Tum tespitleri skora gore BUYUKTEN KUCUGE sirala
    2. Sirayla her tespiti, henuz eslesmemis GT'lerden IoU'su en yuksek
       olanla esle (IoU >= esik ise TP, degilse FP)
    3. Kumulatif precision/recall egrisini cikar
    4. AP = egrinin altindaki alan (tum-nokta interpolasyonu)
"""

import argparse
import glob
import os

import cv2
import numpy as np

import presets
import cdnet_yukle as cd
import edges
from boxes import iou
from detector import HybridDetector
from main import Config


def gt_boxes_from_mask(gt, min_area=80):
    """CDnet maskesinden kutu ground truth cikar (baglantili bilesenler)."""
    fg = (gt == 255).astype(np.uint8)
    if not fg.any():
        return []
    n, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a >= min_area:
            out.append((float(x), float(y), float(x + w), float(y + h)))
    return out


def average_precision(dets, gts, iou_thr=0.5):
    """
    dets : [(kare_no, kutu, skor), ...]
    gts  : {kare_no: [kutu, ...]}
    Donen: (AP, precision_dizisi, recall_dizisi)
    """
    toplam_gt = sum(len(v) for v in gts.values())
    if toplam_gt == 0 or not dets:
        return float("nan"), None, None

    dets = sorted(dets, key=lambda d: -d[2])
    kullanilmis = {k: np.zeros(len(v), dtype=bool) for k, v in gts.items()}

    tp = np.zeros(len(dets), dtype=np.float64)
    fp = np.zeros(len(dets), dtype=np.float64)

    for i, (kare, kutu, _) in enumerate(dets):
        aday = gts.get(kare, [])
        if not aday:
            fp[i] = 1
            continue
        skorlar = [iou(kutu, g) for g in aday]
        j = int(np.argmax(skorlar))
        # Her GT yalnizca BIR kez eslesebilir; ikinci tespit FP olur
        # (yoksa ayni kisiyi 5 kez tespit etmek AP'yi sisirirdi).
        if skorlar[j] >= iou_thr and not kullanilmis[kare][j]:
            tp[i] = 1
            kullanilmis[kare][j] = True
        else:
            fp[i] = 1

    ktp, kfp = np.cumsum(tp), np.cumsum(fp)
    recall = ktp / toplam_gt
    precision = ktp / np.maximum(ktp + kfp, 1e-9)

    # Tum-nokta interpolasyonu: precision'i sagdan monoton azalan yap
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap, precision, recall


def topla(seq, edge_score, limit=2000, mode="uzak", method="frei_chen"):
    """Bir sekansi isle, (tespitler, gt_kutulari) dondur."""
    cfg = presets.apply(Config(), mode)
    ilk = cv2.imread(sorted(glob.glob(os.path.join(seq, "input", "*.jpg")))[0])
    # CDnet kareleri kucuk; esikleri kare alanina gore olcekle
    olcek = (ilk.shape[0] * ilk.shape[1]) / (640 * 480)
    cfg.MIN_AREA = max(120, int(1800 * olcek))
    cfg.MIN_HEIGHT = max(12, int(60 * ilk.shape[0] / 480))
    cfg.MIN_ASPECT, cfg.MAX_ASPECT = 0.10, 1.60
    cfg.EDGE_SCORE = edge_score
    cfg.EDGE_METHOD = method

    det = HybridDetector(cfg, enable_hog=False)
    inp = sorted(glob.glob(os.path.join(seq, "input", "*.jpg")))
    gtf = sorted(glob.glob(os.path.join(seq, "groundtruth", "*.png")))
    t0, t1 = cd.read_temporal_roi(seq, len(inp))

    dets, gts = [], {}
    for i, (fp, gp) in enumerate(zip(inp, gtf), start=1):
        if i > min(t1, limit):
            break
        frame = cv2.imread(fp)
        if frame is None:
            continue
        det.motion_mask(frame)          # model her karede beslenmeli
        if i < t0:
            continue
        d, _ = det.detect(frame)
        for x in d:
            dets.append((i, x.box, x.score))
        gts[i] = gt_boxes_from_mask(cv2.imread(gp, cv2.IMREAD_GRAYSCALE))
    return dets, gts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seqs", nargs="+", help="CDnet sekans klasorleri")
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--iou", type=float, default=0.5)
    args = ap.parse_args()

    print(f"mAP@{args.iou:.2f}   (GT kutulari maskeden turetildi - yaklasiktir)")
    print(f"  {'sekans':<18}{'kapali':>10}{'acik':>10}{'degisim':>12}")
    print("  " + "-" * 50)

    toplam = {False: [], True: []}
    for s in args.seqs:
        satir = {}
        for ac in (False, True):
            dets, gts = topla(s, ac, args.limit)
            a, _, _ = average_precision(dets, gts, args.iou)
            satir[ac] = a
            toplam[ac].append(a)
        d = satir[True] - satir[False]
        print(f"  {os.path.basename(s):<18}{satir[False]:>10.4f}{satir[True]:>10.4f}"
              f"{d:>+12.4f}")

    k = float(np.nanmean(toplam[False])); a = float(np.nanmean(toplam[True]))
    print("  " + "-" * 50)
    print(f"  {'ORTALAMA':<18}{k:>10.4f}{a:>10.4f}{a-k:>+12.4f}")


if __name__ == "__main__":
    main()
