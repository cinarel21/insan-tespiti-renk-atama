"""
Tespit basarimi olcumu: Precision, Recall, AP ve mAP.

TERIMLER
--------
Bir tespiti "dogru" saymak icin bir kurala ihtiyac var. Kural: tespit kutusu ile
gercek (ground truth) kutunun IoU'su bir esigin uzerindeyse DOGRU.

    TP (True Positive)  : gercekten insan var, dogru buldun
    FP (False Positive) : insan yok ama "var" dedin (false positive)
    FN (False Negative) : insan var ama kacirdin

    Precision = TP / (TP + FP)   -> "bulduklarimin ne kadari gercek?"
    Recall    = TP / (TP + FN)   -> "gerceklerin ne kadarini buldum?"

Bu ikisi birbirinin dusmanidir: esigi dusurursen recall artar precision duser.
Tek bir esikte karar vermek yaniltici olur.

    AP (Average Precision) : tum esikler icin precision-recall egrisinin ALTINDAKI ALAN.
                             Tek sayiya indirger, esik secimine bagimli degildir.
    mAP                    : AP'nin sinif sayisi (bizde 1: insan) ve/veya IoU esikleri
                             uzerinden ortalamasi.
                             mAP@0.5      -> tek esik, gevsek (PASCAL VOC)
                             mAP@0.5:0.95 -> 0.50'den 0.95'e 10 esik ortalamasi (COCO),
                                             kutu hassasiyetini de olcer, cok daha zor.

KULLANIM
--------
    from metrics import mean_average_precision
    preds = [(frame_id, (x1,y1,x2,y2), score), ...]
    gts   = {frame_id: [(x1,y1,x2,y2), ...], ...}
    print(mean_average_precision(preds, gts))

Kendi kendine test:
    python metrics.py
"""

import numpy as np

from boxes import iou


# ------------------------------------------------------------------ PR egrisi
def precision_recall_curve(preds, gts, iou_thr=0.5):
    """
    preds : [(frame_id, box, score), ...]
    gts   : {frame_id: [box, ...]}
    Donen : (recall dizisi, precision dizisi, tp, fp, toplam_gt)
    """
    total_gt = sum(len(v) for v in gts.values())
    if total_gt == 0:
        return np.array([]), np.array([]), 0, 0, 0

    # En guvenli tespitten en guvensize dogru sirala. AP'nin tanimi bunu gerektirir:
    # egri, esigi yavas yavas dusurerek cizilir.
    preds = sorted(preds, key=lambda p: -p[2])

    matched = {fid: np.zeros(len(boxes), dtype=bool) for fid, boxes in gts.items()}
    tp = np.zeros(len(preds), dtype=np.float32)
    fp = np.zeros(len(preds), dtype=np.float32)

    for i, (fid, box, _score) in enumerate(preds):
        gt_boxes = gts.get(fid, [])
        best_j, best_iou = -1, 0.0
        for j, g in enumerate(gt_boxes):
            if matched[fid][j]:
                continue  # bir gercek kutu yalnizca BIR tespitle eslesebilir;
                          # ayni kisiye iki kutu cizersen ikincisi FP olur
            v = iou(box, g)
            if v > best_iou:
                best_iou, best_j = v, j

        if best_j >= 0 and best_iou >= iou_thr:
            tp[i] = 1
            matched[fid][best_j] = True
        else:
            fp[i] = 1

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)

    recall = tp_cum / total_gt
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
    return recall, precision, int(tp.sum()), int(fp.sum()), total_gt


# --------------------------------------------------------------------- AP
def average_precision(preds, gts, iou_thr=0.5):
    """
    PR egrisinin altindaki alan (COCO'nun kullandigi "tum noktalar" yontemi).

    Once precision egrisi soldan saga MONOTON AZALAN hale getirilir
    (her noktada, sagindaki en yuksek precision'a cekilir). Bu, egrideki
    testere disi dalgalanmalarin AP'yi sisirmesini engeller.
    """
    recall, precision, *_ = precision_recall_curve(preds, gts, iou_thr)
    if recall.size == 0:
        return 0.0

    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))

    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def mean_average_precision(preds, gts, thresholds=None):
    """mAP@0.5:0.95 (COCO). thresholds=[0.5] verirsen mAP@0.5 (VOC) olur."""
    if thresholds is None:
        thresholds = np.arange(0.5, 1.0, 0.05)
    aps = [average_precision(preds, gts, float(t)) for t in thresholds]
    return float(np.mean(aps)), {round(float(t), 2): round(a, 4)
                                 for t, a in zip(thresholds, aps)}


def summary(preds, gts, iou_thr=0.5):
    """Tek esikte okunakli ozet - hangi hatayi yaptigini gormek icin."""
    recall, precision, tp, fp, total_gt = precision_recall_curve(preds, gts, iou_thr)
    fn = total_gt - tp
    p = tp / max(tp + fp, 1)
    r = tp / max(total_gt, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    return {
        "IoU_esigi": iou_thr,
        "TP": tp, "FP": fp, "FN": fn,
        "Precision": round(p, 4),
        "Recall": round(r, 4),
        "F1": round(f1, 4),
        "AP": round(average_precision(preds, gts, iou_thr), 4),
    }


# ==================================================================== piksel
# Kutu yerine MASKE karsilastirmasi.
#
# CDnet gibi arka plan cikarma benchmark'larinda ground truth kutu degil,
# piksel maskesidir. Bu bizim lehimize: pipeline'in 1. ve 2. asamasi zaten
# maske uretiyor (detector.motion_mask), kutuya cevirmeden dogrudan
# karsilastirilabilir. Kutu tabanli olcumden daha hassastir - siluetin gercek
# sekle ne kadar uydugunu soyler.

def pixel_confusion(pred_mask, gt_mask, valid_mask=None):
    """
    Iki ikili maskeyi piksel piksel karsilastirir.

    pred_mask  : senin ciktin (0 / 255)
    gt_mask    : ground truth (0 / 255)
    valid_mask : True olan pikseller sayilir, False olanlar TAMAMEN ATLANIR.
                 CDnet'te "bilinmeyen" ve "ROI disi" pikseller icin gerekli -
                 onlari hataya yazmak haksiz olur.

    Donen: (TP, FP, FN, TN)
    """
    p = pred_mask > 127
    g = gt_mask > 127

    if valid_mask is not None:
        v = valid_mask.astype(bool)
        p, g = p & v, g & v
        tn = int(np.count_nonzero((~p) & (~g) & v))
    else:
        tn = int(np.count_nonzero((~p) & (~g)))

    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p & (~g)))
    fn = int(np.count_nonzero((~p) & g))
    return tp, fp, fn, tn


def pixel_metrics(tp, fp, fn, tn):
    """
    CDnet'in resmi metrikleri.

    Kutu tabanli olculerden farkli olarak burada TN anlamlidir: maskede
    "arka plan" pikselleri sayilidir ve dogru bilmek bir basaridir.
    (Tespit isinde TN sonsuzdur, o yuzden orada kullanilmaz.)
    """
    denom = lambda a, b: a / b if b else 0.0

    recall = denom(tp, tp + fn)              # gercek on plani ne kadar buldun
    precision = denom(tp, tp + fp)           # on plan dedigin ne kadar dogruydu
    specificity = denom(tn, tn + fp)         # arka plani ne kadar dogru biraktin
    fpr = denom(fp, fp + tn)                 # false positive orani
    fnr = denom(fn, tp + fn)                 # kacirma orani
    total = tp + fp + fn + tn
    pwc = 100.0 * denom(fn + fp, total)      # yanlis siniflandirilan piksel yuzdesi
    f1 = denom(2 * precision * recall, precision + recall)

    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Recall": recall,
        "Precision": precision,
        "Specificity": specificity,
        "FPR": fpr,
        "FNR": fnr,
        "PWC": pwc,
        "F1": f1,
    }


# ------------------------------------------------------------------- test
if __name__ == "__main__":
    # 2 karelik minik bir ornek
    gts = {
        0: [(10, 10, 60, 130), (100, 20, 150, 140)],
        1: [(12, 12, 62, 132)],
    }
    preds = [
        (0, (11, 11, 61, 131), 0.95),   # 1. kutuyla neredeyse birebir  -> TP
        (0, (105, 25, 155, 145), 0.80), # 2. kutuya yakin               -> TP
        (0, (300, 300, 340, 400), 0.60),# ortada bir sey yok            -> FP
        (1, (13, 13, 63, 133), 0.90),   # TP
        (1, (13, 13, 63, 133), 0.55),   # ayni kisiye ikinci kutu       -> FP
    ]

    print("--- Tek esik ozeti ---")
    for k, v in summary(preds, gts, 0.5).items():
        print(f"  {k:10s}: {v}")

    m, detail = mean_average_precision(preds, gts)
    print(f"\nmAP@0.5      : {average_precision(preds, gts, 0.5):.4f}")
    print(f"mAP@0.5:0.95 : {m:.4f}")
    print("esik bazinda :", detail)

    # --- piksel metrikleri ---
    print()
    print("--- Piksel seviyesi (maske karsilastirmasi) ---")
    gt_m = np.zeros((10, 10), np.uint8); gt_m[:, :5] = 255   # sol yari on plan
    pr_m = np.zeros((10, 10), np.uint8); pr_m[:, :4] = 255   # bir sutun eksik
    tp, fp, fn, tn = pixel_confusion(pr_m, gt_m)
    assert (tp, fp, fn, tn) == (40, 0, 10, 50), (tp, fp, fn, tn)
    pm = pixel_metrics(tp, fp, fn, tn)
    print(f"  TP {tp}  FP {fp}  FN {fn}  TN {tn}")
    print(f"  Recall {pm['Recall']:.3f}  Precision {pm['Precision']:.3f}  "
          f"F1 {pm['F1']:.3f}  PWC {pm['PWC']:.2f}")

    # gecersiz bolge tamamen atlanmali
    valid = np.zeros((10, 10), bool); valid[:, :5] = True
    tp2, fp2, fn2, tn2 = pixel_confusion(pr_m, gt_m, valid)
    assert (tp2, fp2, fn2, tn2) == (40, 0, 10, 0), (tp2, fp2, fn2, tn2)
    print("  [OK] gecersiz bolgeler olcume katilmiyor")
