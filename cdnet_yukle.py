"""
CDnet (changedetection.net) benchmark'ini okur ve pipeline'i PIKSEL
seviyesinde degerlendirir.

NEDEN PIKSEL, NEDEN KUTU DEGIL
    CDnet arka plan cikarma yontemlerini olcmek icin tasarlandi - yani senin
    yonteminin sinifi icin. Ground truth'u kutu degil MASKE.

    Bu bizim lehimize: pipeline'in 1. ve 2. asamasi (MOG2 + morfoloji) zaten
    maske uretiyor. Kutuya cevirmeden dogrudan karsilastirilir ve siluetin
    gercek sekle ne kadar uydugu olculur - kutu tabanli olcumden daha hassas.

KLASOR YAPISI
    baseline/highway/
      input/           in000001.jpg, in000002.jpg, ...
      groundtruth/     gt000001.png, gt000002.png, ...
      ROI.bmp          degerlendirilecek bolge (beyaz = say, siyah = sayma)
      temporalROI.txt  "470 1700" -> sadece bu kare araligi degerlendirilir

GROUND TRUTH PIKSEL DEGERLERI
      0   arka plan
     50   GOLGE        -> resmi degerlendirmede ARKA PLAN sayilir
     85   ROI disi     -> TAMAMEN ATLANIR
    170   belirsiz     -> TAMAMEN ATLANIR (nesne siniri)
    255   on plan

    85 ve 170'i hataya yazmak haksiz olur; onlar "bilinmiyor" demek.

temporalROI NEDEN ONEMLI
    CDnet ilk N kareyi arka plan modelini kurmak icin ayirir ve
    DEGERLENDIRMEYE KATMAZ. Bizim WARMUP_FRAMES mantiginin resmi karsiligi.
    Bunu atlarsan isinma karelerini hata sayar ve skorun haksiz yere duser -
    OTB olcumunde ayni hata Success'i 0.93'ten 0.75'e dusurmustu.

Calistirma:
    python cdnet_yukle.py dataset2014/baseline/highway
    python cdnet_yukle.py dataset2014/baseline/highway --eval
    python cdnet_yukle.py dataset2014/baseline --eval        # tum kategori
    python cdnet_yukle.py dataset2014/baseline/highway --eval --save cikti
    python cdnet_yukle.py . --eval --show            # olcerken canli izle
    python cdnet_yukle.py . --eval --show --delay 30 # normal video hizinda
"""

import argparse
import glob
import os

import cv2
import numpy as np

import edges

from metrics import pixel_confusion, pixel_metrics

# CDnet ground truth kodlari
GT_BACKGROUND = 0
GT_SHADOW = 50
GT_OUTSIDE_ROI = 85
GT_UNKNOWN = 170
GT_FOREGROUND = 255


# ------------------------------------------------------------------ okuma
def read_temporal_roi(seq_dir, n_frames):
    """
    temporalROI.txt -> (ilk_kare, son_kare)  1-tabanli, ikisi de dahil.
    Dosya yoksa tum kareler degerlendirilir.
    """
    path = os.path.join(seq_dir, "temporalROI.txt")
    if not os.path.exists(path):
        return 1, n_frames
    try:
        parts = open(path).read().split()
        return int(parts[0]), int(parts[1])
    except (ValueError, IndexError):
        return 1, n_frames


def read_roi(seq_dir, shape):
    """
    ROI.bmp -> bool maske. Beyaz olan yerler degerlendirilir.
    Dosya yoksa tum kare gecerli sayilir.
    """
    for name in ("ROI.bmp", "ROI.jpg", "ROI.png"):
        path = os.path.join(seq_dir, name)
        if os.path.exists(path):
            roi = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if roi is not None:
                if roi.shape != shape:
                    roi = cv2.resize(roi, (shape[1], shape[0]),
                                     interpolation=cv2.INTER_NEAREST)
                return roi > 127
    return np.ones(shape, dtype=bool)


def gt_to_masks(gt):
    """
    CDnet ground truth goruntusunu ikiye ayirir:
      fg    : on plan mi? (255 -> True)
      valid : bu piksel sayilsin mi? (85 ve 170 -> False)

    Golge (50) arka plan sayilir - resmi degerlendirme boyle yapar ve bizim
    pipelinemiz da golgeyi zaten atiyor, tutarli.
    """
    fg = gt >= 200
    valid = (gt != GT_OUTSIDE_ROI) & (gt != GT_UNKNOWN)
    return fg, valid


def find_sequences(path):
    """
    Verilen yol tek bir video mu, yoksa kategori klasoru mu?

    Yol hic yoksa os.listdir ham FileNotFoundError firlatir ve asagidaki
    yardimci mesaj hic gorunmez; onu burada yakalayip anlasilir hale getiriyoruz.
    """
    if not os.path.isdir(path):
        raise SystemExit(
            f"Klasor yok: {path}\n"
            "  Zip'i nereye cikardigini kontrol et. CDnet videolari bazen\n"
            "  dogrudan calisma klasorune acilir (highway/, office/ ...),\n"
            "  bazen dataset2014/baseline/ altina.\n"
            "  Bulundugun klasoru taratmak icin:  python cdnet_yukle.py .")

    if os.path.isdir(os.path.join(path, "input")):
        return [path]

    subs = [os.path.join(path, d) for d in sorted(os.listdir(path))
            if os.path.isdir(os.path.join(path, d))]
    return [s for s in subs if os.path.isdir(os.path.join(s, "input"))]


# ------------------------------------------------------------------ olcum
def evaluate(seq_dir, mode="uzak", limit=0, save=None, show=False, delay=1,
             kenar=0.0):
    """Pipeline'i sekans uzerinde calistirir, maskeyi ground truth ile karsilastirir."""
    import presets
    from detector import HybridDetector
    from main import Config

    inputs = sorted(glob.glob(os.path.join(seq_dir, "input", "*.jpg")) +
                    glob.glob(os.path.join(seq_dir, "input", "*.png")))
    gts = sorted(glob.glob(os.path.join(seq_dir, "groundtruth", "*.png")))
    if not inputs:
        raise SystemExit(f"input/ bos veya yok: {seq_dir}")
    if not gts:
        raise SystemExit(f"groundtruth/ bos veya yok: {seq_dir}")

    n = min(len(inputs), len(gts))
    first = cv2.imread(inputs[0])
    if first is None:
        raise SystemExit(f"Goruntu okunamadi: {inputs[0]}")
    shape = first.shape[:2]

    t_start, t_end = read_temporal_roi(seq_dir, n)
    roi = read_roi(seq_dir, shape)

    cfg = presets.apply(Config(), mode)
    cfg.PROC_WIDTH = first.shape[1]
    # CDnet kendi isinma araligini veriyor (temporalROI); bizim ek isinmamiz
    # onun icinde kalsin, cift saymayalim.
    cfg.WARMUP_FRAMES = 0
    det = HybridDetector(cfg, enable_hog=False)

    # HOG kapali: CDnet "hareket eden her sey" istiyor - araba, bisiklet, insan
    # hepsi on plan. HOG sadece insan onaylar, digerlerini eleyip recall'u
    # haksiz yere dusururdu. Burada olculen sey arka plan cikarma kalitesi.

    totals = dict(tp=0, fp=0, fn=0, tn=0)
    per_frame_f1 = []
    evaluated = 0
    saved = 0

    for i in range(n):
        if limit and evaluated >= limit:
            break
        frame = cv2.imread(inputs[i])
        if frame is None:
            continue

        _dets, mask = det.detect(frame)      # sadece maske lazim
        if kenar > 0:
            mask = edges.mask_filtresi(frame, mask, kenar)

        frame_no = i + 1                     # CDnet 1-tabanli
        if not (t_start <= frame_no <= t_end):
            continue                         # isinma araligi - degerlendirme yok

        gt = cv2.imread(gts[i], cv2.IMREAD_GRAYSCALE)
        if gt is None:
            continue
        if gt.shape != mask.shape:
            gt = cv2.resize(gt, (mask.shape[1], mask.shape[0]),
                            interpolation=cv2.INTER_NEAREST)

        fg, valid = gt_to_masks(gt)
        valid = valid & roi

        tp, fp, fn, tn = pixel_confusion(mask, fg.astype(np.uint8) * 255, valid)
        totals["tp"] += tp; totals["fp"] += fp
        totals["fn"] += fn; totals["tn"] += tn
        per_frame_f1.append(pixel_metrics(tp, fp, fn, tn)["F1"])
        evaluated += 1

        # --- canli izleme ---
        if show:
            panel = compare_panel(frame, mask, fg, valid)
            m_now = pixel_metrics(totals["tp"], totals["fp"],
                                  totals["fn"], totals["tn"])
            bar = (f"{os.path.basename(seq_dir.rstrip('/'))}  kare {frame_no}"
                   f"   Recall {m_now['Recall']:.3f}"
                   f"   Precision {m_now['Precision']:.3f}"
                   f"   F1 {m_now['F1']:.3f}")
            cv2.rectangle(panel, (0, panel.shape[0] - 24),
                          (panel.shape[1], panel.shape[0]), (0, 0, 0), -1)
            cv2.putText(panel, bar, (8, panel.shape[0] - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

            # Panel 4 kare genisliginde; buyuk sekanslarda ekrana sigmaz.
            if panel.shape[1] > 1600:
                sc = 1600 / panel.shape[1]
                panel = cv2.resize(panel, None, fx=sc, fy=sc,
                                   interpolation=cv2.INTER_AREA)

            cv2.imshow("CDnet - girdi | maske | ground truth | fark", panel)
            key = cv2.waitKey(delay) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):                 # duraklat
                while True:
                    k2 = cv2.waitKey(30) & 0xFF
                    if k2 in (ord(" "), ord("q")):
                        break
                if k2 == ord("q"):
                    break

        if save and saved < 3 and fg.any():
            os.makedirs(save, exist_ok=True)
            panel = compare_panel(frame, mask, fg, valid)
            name = os.path.basename(seq_dir.rstrip("/\\"))
            cv2.imwrite(os.path.join(save, f"{name}_{frame_no:06d}.png"), panel)
            saved += 1

    if show:
        cv2.destroyAllWindows()

    m = pixel_metrics(totals["tp"], totals["fp"], totals["fn"], totals["tn"])
    m["frames"] = evaluated
    m["range"] = (t_start, t_end)
    m["frame_f1_mean"] = float(np.mean(per_frame_f1)) if per_frame_f1 else 0.0
    return m


def compare_panel(frame, mask, fg, valid):
    """Yan yana: girdi | senin masken | ground truth | fark."""
    def bgr(m):
        return cv2.cvtColor((m.astype(np.uint8) * 255) if m.dtype == bool else m,
                            cv2.COLOR_GRAY2BGR)

    diff = np.zeros(frame.shape, np.uint8)
    p = (mask > 127) & valid
    g = fg & valid
    diff[p & g] = (90, 200, 90)        # dogru        - yesil
    diff[p & ~g] = (80, 80, 230)       # false positive - kirmizi
    diff[~p & g] = (60, 190, 230)      # kacan        - sari

    panel = np.hstack([frame, bgr(mask), bgr(g), diff])
    labels = ["girdi", "senin maske", "ground truth", "yesil=dogru kirmizi=FP sari=FN"]
    w = frame.shape[1]
    cv2.rectangle(panel, (0, 0), (panel.shape[1], 22), (0, 0, 0), -1)
    for k, t in enumerate(labels):
        cv2.putText(panel, t, (k * w + 6, 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


# ------------------------------------------------------------------ rapor
def report(name, m):
    print(f"\n--- {name} ---")
    print(f"  Degerlendirilen kare : {m['frames']}   "
          f"(temporalROI: {m['range'][0]}-{m['range'][1]})")
    print(f"  Recall      {m['Recall']:.3f}   <- gercek on planin ne kadarini buldun")
    print(f"  Precision   {m['Precision']:.3f}   <- on plan dedigin ne kadari dogruydu")
    print(f"  F1          {m['F1']:.3f}")
    print(f"  Specificity {m['Specificity']:.3f}   FPR {m['FPR']:.4f}   "
          f"FNR {m['FNR']:.3f}")
    print(f"  PWC         {m['PWC']:.2f}%  <- yanlis siniflandirilan piksel yuzdesi")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="CDnet video klasoru veya kategori klasoru")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--mode", default="uzak")
    ap.add_argument("--limit", type=int, default=0, help="sadece ilk N kare")
    ap.add_argument("--save", default=None, help="karsilastirma panellerini buraya yaz")
    ap.add_argument("--show", action="store_true",
                    help="olcum yapilirken canli izle (q = cik, bosluk = duraklat)")
    ap.add_argument("--kenar", type=float, default=0.0,
                    help="maskeyi Frei-Chen kenar enerjisiyle suz (0=kapali, "
                         "denemeye 0.05 ile basla)")
    ap.add_argument("--delay", type=int, default=1,
                    help="kare bekleme (ms). 1 = hizli, 30 = normal hiz")
    args = ap.parse_args()

    seqs = find_sequences(args.path)
    if not seqs:
        raise SystemExit(
            f"CDnet sekansi bulunamadi: {args.path}\n"
            "  Beklenen yapi:  <klasor>/input/  ve  <klasor>/groundtruth/\n"
            "  Kategori klasoru de verebilirsin (icindeki tum videolar islenir).")

    print(f"Bulunan sekans: {len(seqs)}")
    for s in seqs:
        n = len(glob.glob(os.path.join(s, "input", "*.jpg")))
        t0, t1 = read_temporal_roi(s, n)
        print(f"  {os.path.basename(s):<20} {n:5d} kare   "
              f"degerlendirme araligi {t0}-{t1}")

    if not args.eval:
        print("\nOlcum icin --eval ekle.")
        return

    results = {}
    for s in seqs:
        name = os.path.basename(s.rstrip("/\\"))
        m = evaluate(s, mode=args.mode, limit=args.limit, save=args.save,
                     kenar=args.kenar,
                     show=args.show, delay=args.delay)
        results[name] = m
        report(name, m)

    if len(results) > 1:
        print("\n" + "=" * 58)
        print(f"{'sekans':<20}{'Recall':>9}{'Prec':>9}{'F1':>9}{'PWC':>10}")
        print("-" * 58)
        for k, m in results.items():
            print(f"{k:<20}{m['Recall']:>9.3f}{m['Precision']:>9.3f}"
                  f"{m['F1']:>9.3f}{m['PWC']:>9.2f}%")
        mean_f1 = float(np.mean([m["F1"] for m in results.values()]))
        print("-" * 58)
        print(f"{'KATEGORI ORTALAMASI':<20}{'':>9}{'':>9}{mean_f1:>9.3f}")
        print("=" * 58)


if __name__ == "__main__":
    main()
