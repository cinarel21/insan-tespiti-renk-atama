"""
Kutu (bounding box) matematigi.

Burada projenin "tek kutu belirleme" isi cozuluyor:
  - iou            : iki kutu ne kadar ortusuyor?
  - iou_matrix     : NxM toplu IoU (tracker eslestirmesi icin)
  - nms            : ust uste binen kutulardan en iyisini birak (klasik)
  - nms_merge      : ust uste binenleri SILME, agirlikli ortalamasini al (daha kararli kutu)
  - merge_fragments: ayni insanin kopuk parcalarini (bas/govde/bacak) tek kutuda birlestir

Kutu formati her yerde xyxy = (x1, y1, x2, y2). Kaynakta karisiklik olmasin diye
xywh <-> xyxy cevirileri de burada.
"""

import cv2
import numpy as np


# ---------------------------------------------------------------- format
def xywh_to_xyxy(b):
    x, y, w, h = b
    return (x, y, x + w, y + h)


def xyxy_to_xywh(b):
    x1, y1, x2, y2 = b
    return (x1, y1, x2 - x1, y2 - y1)


def box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def box_center(b):
    return ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)


def clip_box(b, w, h):
    return (
        int(max(0, min(b[0], w - 1))),
        int(max(0, min(b[1], h - 1))),
        int(max(0, min(b[2], w))),
        int(max(0, min(b[3], h))),
    )


# ---------------------------------------------------------------- IoU
def iou(a, b):
    """
    Intersection over Union: kesisim alani / birlesim alani.
    0.0 = hic ortusmuyor, 1.0 = birebir ayni kutu.

        IoU = ---- kesisim ----
              alan(A) + alan(B) - kesisim
    """
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0

    union = box_area(a) + box_area(b) - inter
    return float(inter / max(union, 1e-6))


def iou_matrix(A, B):
    """A (N,4) ve B (M,4) arasindaki tum IoU'lari tek seferde -> (N,M)."""
    if len(A) == 0 or len(B) == 0:
        return np.zeros((len(A), len(B)), dtype=np.float32)

    A = np.asarray(A, dtype=np.float32)
    B = np.asarray(B, dtype=np.float32)

    x1 = np.maximum(A[:, None, 0], B[None, :, 0])
    y1 = np.maximum(A[:, None, 1], B[None, :, 1])
    x2 = np.minimum(A[:, None, 2], B[None, :, 2])
    y2 = np.minimum(A[:, None, 3], B[None, :, 3])

    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)

    area_a = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1])
    area_b = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter

    return (inter / np.maximum(union, 1e-6)).astype(np.float32)


def ioa(a, b):
    """Intersection over Area(a): a'nin ne kadari b'nin icinde? Ic ice kutular icin."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return float(inter / max(box_area(a), 1e-6))


# ---------------------------------------------------------------- NMS
def nms(boxes, scores, iou_thr=0.45):
    """
    Non-Maximum Suppression (klasik / greedy).

    Mantik:
      1. Kutular skora gore buyukten kucuge siralanir.
      2. En yuksek skorlu kutu secilir ve listeye alinir.
      3. Onunla IoU > esik olan tum kutular ELENIR (ayni nesne kabul edilir).
      4. Kalanlarla 2'ye don.

    Donen: hayatta kalan kutularin indeksleri.
    """
    if len(boxes) == 0:
        return []

    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        ious = iou_matrix(boxes[i][None, :], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thr]

    return keep


def nms_merge(boxes, scores, iou_thr=0.45):
    """
    NMS'in "birlestiren" versiyonu (weighted box fusion mantigi).

    Klasik NMS elenen kutuyu COPE ATAR. Burada ise elenen kutular, kalan kutunun
    skoruyla agirliklandirilmis ORTALAMASINA katilir. Sonuc: kare kare titremeyen,
    daha kararli tek bir kutu. Projedeki "tek kutu belirleme" tam olarak bu.

    Donen: (birlesmis_kutular, birlesmis_skorlar)
    """
    if len(boxes) == 0:
        return [], []

    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    order = list(scores.argsort()[::-1])

    out_boxes, out_scores = [], []
    while order:
        i = order[0]
        cluster = [i]
        rest = []
        for j in order[1:]:
            if iou(boxes[i], boxes[j]) > iou_thr:
                cluster.append(j)      # ayni nesne -> kumeye kat
            else:
                rest.append(j)         # farkli nesne -> sonraki tura
        order = rest

        idx = np.array(cluster)
        w = scores[idx]
        w = w / max(w.sum(), 1e-6)
        merged = (boxes[idx] * w[:, None]).sum(axis=0)

        out_boxes.append(tuple(float(v) for v in merged))
        out_scores.append(float(scores[idx].max()))

    return out_boxes, out_scores


# ---------------------------------------------------------------- parca birlestirme
def _x_overlap_ratio(a, b):
    """Iki kutunun yatayda ortusme orani (dar olanina gore)."""
    ov = min(a[2], b[2]) - max(a[0], b[0])
    if ov <= 0:
        return 0.0
    narrow = min(a[2] - a[0], b[2] - b[0])
    return float(ov / max(narrow, 1e-6))


def _y_gap(a, b):
    """Iki kutu arasindaki dikey bosluk (ortusuyorlarsa 0)."""
    if a[3] < b[1]:
        return b[1] - a[3]
    if b[3] < a[1]:
        return a[1] - b[3]
    return 0.0


def merge_fragments(boxes, max_y_gap=30, min_x_overlap=0.35, iou_thr=0.05,
                    y_gap_ratio=0.0):
    """
    Arka plan cikarmadan gelen maskede bir insan cogu zaman PARCALI cikar:
    bas ayri, govde ayri, bacaklar ayri blob olur.

    Bu fonksiyon union-find ile su iki kosuldan biri saglanan kutulari
    ayni gruba koyar ve grubun birlesim kutusunu dondurur:
      (a) IoU > iou_thr                                  -> zaten ic ice
      (b) yatayda ortusuyorlar VE dikey bosluk kucuk      -> ayni kisinin parcalari

    Yan yana duran iki AYRI insan yatayda ortusmedigi icin birlesmez.

    y_gap_ratio: izin verilen dikey bosluk, kutu YUKSEKLIGININ orani olarak da
    hesaplanir ve max_y_gap ile buyuk olani alinir. Sabit piksel esigi tek basina
    yetmez: kamera kisiye yakinsa her sey buyur, bas ile govde arasindaki bosluk
    da buyur ve sabit 34 px esigi asilir -> tek kisi IKI ayri kutuya bolunur,
    iki ayri ID alir. Oranli esik her mesafede calisir.
    """
    n = len(boxes)
    if n <= 1:
        return list(boxes)

    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(n):
        for j in range(i + 1, n):
            a, b = boxes[i], boxes[j]
            same = iou(a, b) > iou_thr
            if not same:
                tallest = max(a[3] - a[1], b[3] - b[1])
                gap_limit = max(max_y_gap, y_gap_ratio * tallest)
                same = (_x_overlap_ratio(a, b) >= min_x_overlap
                        and _y_gap(a, b) <= gap_limit)
            if same:
                union(i, j)

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    merged = []
    for idxs in groups.values():
        xs1 = min(boxes[i][0] for i in idxs)
        ys1 = min(boxes[i][1] for i in idxs)
        xs2 = max(boxes[i][2] for i in idxs)
        ys2 = max(boxes[i][3] for i in idxs)
        merged.append((xs1, ys1, xs2, ys2))

    return merged


# ---------------------------------------------------------------- blob bolme
def split_wide_blob(mask, box, person_aspect=0.42, min_valley_sep=0.55,
                    smooth=9):
    """
    Yan yana duran kisileri tek blobdan ayirir.

    SORUN: merge_fragments "bir kisinin kopuk parcalari" ile "yan yana duran
    ayri kisiler"i ayirt edemez; ikisi de yatayda ortusur ve dikeyde yakindir.
    Kalabalikta uc kisi tek kutuya birlesir, ucu birden tek ID alir ve recall
    coker (olcum: sokak videosunda recall 0.557).

    COZUM: bir insanin en/boy orani sinirlidir (kabaca w/h <= 0.42 ayakta).
    Blob bundan genisse icinde birden fazla kisi vardir. Kac kisi oldugu
    genislikten tahmin edilir, sonra maskenin DIKEY IZDUSUM PROFILINDEKI
    (her sutundaki dolu piksel sayisi) vadilerden bolunur - vadiler kisiler
    arasindaki bosluklardir.

    mask         : ikili on plan maskesi (tum kare)
    box          : bolunecek kutu (xyxy)
    person_aspect: tek bir kisi icin beklenen en/boy orani.
                   Sokak videosunda taranarak secildi (5 yaya, ground truth ile):
                       kapali      -> Recall 0.557  F1 0.637  9 kararli ID
                       pa = 0.35   -> Recall 0.601  F1 0.655  6 kararli ID  <-
                       pa = 0.42   -> Recall 0.567  F1 0.632  7 kararli ID
                       pa = 0.50   -> Recall 0.559  F1 0.630  8 kararli ID
                   mAP degismiyor (0.466 -> 0.465) ama recall ve ID kararliligi
                   belirgin iyilesiyor - bu projenin hedefi acisindan onemli olan bu.
    Donen        : kutu listesi (bolunmediyse tek elemanli)
    """
    x1, y1, x2, y2 = [int(v) for v in box]
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return [box]

    expected_w = max(4.0, h * person_aspect)
    n = int(round(w / expected_w))
    if n < 2:
        return [box]

    sub = mask[max(0, y1):y2, max(0, x1):x2]
    if sub.size == 0:
        return [box]

    # Dikey izdusum profili: her sutunda kac dolu piksel var
    prof = (sub > 0).sum(axis=0).astype(np.float32)
    k = max(3, smooth | 1)
    prof = cv2.GaussianBlur(prof.reshape(1, -1), (k, 1), 0).ravel()
    if prof.max() <= 0:
        return [box]

    # Vadi adaylari: yerel minimumlar, kenarlardan uzak
    margin = int(expected_w * min_valley_sep)
    cand = []
    for i in range(margin, len(prof) - margin):
        if prof[i] <= prof[i - 1] and prof[i] <= prof[i + 1]:
            cand.append((float(prof[i]), i))
    if not cand:
        return [box]

    # En derin vadilerden basla, aralarinda yeterli mesafe birak
    cand.sort()
    cuts = []
    for _, i in cand:
        if len(cuts) >= n - 1:
            break
        if all(abs(i - c) >= margin for c in cuts):
            cuts.append(i)
    if not cuts:
        return [box]

    cuts.sort()
    parts, prev = [], 0
    for c in cuts + [w]:
        if c - prev >= max(3, expected_w * 0.45):
            parts.append((x1 + prev, y1, x1 + c, y2))
        prev = c
    return parts if len(parts) >= 2 else [box]
