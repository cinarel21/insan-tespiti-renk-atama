"""
Gorsellestirme katmani.

Uc is yapar:

1) ASAMA PENCERELERI
   Pipeline'in her adimini ayri pencerede gosterir. Neyin nerede bozuldugunu
   gormenin tek yolu budur: son goruntude kutu yoksa, hata maskede mi, morfolojide
   mi, HOG'da mi? Ayri ayri bakinca aninda anlasilir.

2) SILUET CIZIMI
   Kutu cizmek yerine, hareket eden PIKSELLERIN KENDISINI boyar ve cevresine
   kontur ceker. Kutu kaba bir yaklasimdir; siluet kisinin gercek seklidir.

3) MERKEZ BOLGESI
   Ekranin ortasinda bir ilgi bolgesi (ROI) cizer, icindeki kisileri merkeze
   uzakliga gore siralar ve en yakini vurgular.
"""

import cv2
import numpy as np

from boxes import box_center


# ------------------------------------------------------------------ yardimci
def to_bgr(img):
    """Gri goruntuyu 3 kanala cevir (pencerede yan yana gosterebilmek icin)."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def label_image(img, text, color=(255, 255, 255)):
    """Goruntunun ustune baslik seridi ekle (mozaikte hangisi ne, belli olsun)."""
    out = to_bgr(img).copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                color, 1, cv2.LINE_AA)
    return out


def dashed_rect(img, p1, p2, color, thickness=2, dash=14, gap=9):
    """Kesikli dikdortgen. Bolge sinirini nesne kutularindan ayirt etmek icin."""
    x1, y1 = p1
    x2, y2 = p2

    def line(a, b, horizontal):
        start = a
        while start < b:
            end = min(start + dash, b)
            if horizontal:
                cv2.line(img, (start, y1), (end, y1), color, thickness)
                cv2.line(img, (start, y2), (end, y2), color, thickness)
            else:
                cv2.line(img, (x1, start), (x1, end), color, thickness)
                cv2.line(img, (x2, start), (x2, end), color, thickness)
            start = end + gap

    line(x1, x2, True)
    line(y1, y2, False)


def mosaic(images, cols=3, cell_w=320):
    """Birden fazla asamayi tek pencerede izgara halinde birlestirir."""
    if not images:
        return np.zeros((100, 100, 3), np.uint8)

    cells = []
    for img in images:
        h, w = img.shape[:2]
        scale = cell_w / w
        cells.append(cv2.resize(to_bgr(img), (cell_w, max(1, int(h * scale)))))

    cell_h = max(c.shape[0] for c in cells)
    cells = [cv2.copyMakeBorder(c, 0, cell_h - c.shape[0], 0, 0,
                                cv2.BORDER_CONSTANT, value=(20, 20, 20))
             for c in cells]

    rows = []
    for i in range(0, len(cells), cols):
        row = cells[i:i + cols]
        while len(row) < cols:  # son satiri bosluklarla doldur
            row.append(np.full_like(cells[0], 25))
        rows.append(np.hstack(row))
    return np.vstack(rows)


# ------------------------------------------------------------------ siluet
def draw_silhouette(canvas, mask, box, color, alpha=0.45, min_area=60):
    """
    Kutu yerine SILUET ciz.

    mask icindeki hareketli pikselleri track rengiyle harmanlar, sonra o
    bolgenin dis hattini (kontur) ayni renkle ceker.

    Donen: (kontur_sayisi, maske_kirpigi)
           kontur_sayisi 0 ise o kutuda hareketli piksel kalmamis demektir
           (kisi durdu veya arka plana ogrenildi).
           maske_kirpigi, hareket kesilince tekrar cizmek uzere saklanir.
    """
    Himg, Wimg = canvas.shape[:2]
    x1 = max(0, int(box[0])); y1 = max(0, int(box[1]))
    x2 = min(Wimg, int(box[2])); y2 = min(Himg, int(box[3]))
    if x2 - x1 < 3 or y2 - y1 < 3:
        return 0, None

    sub = mask[y1:y2, x1:x2]
    if sub.size == 0 or not sub.any():
        return 0, None

    # 1) Hareketli pikselleri renklendir.
    #
    #    Duz renk harmanlamak ISE YARAMAZ: kisinin ustundeki yesil (60,190,70)
    #    ile atanan magenta (169,53,232) yari yariya karisinca (109,128,142)
    #    yani gri-bej cikar. Zit renkler karisinca doygunluk olur ve "her kisiye
    #    ayri renk" fikri gorsel olarak kaybolur.
    #
    #    Bunun yerine PARLAKLIK KORUYAN renklendirme: bolgenin gri tonunu al,
    #    atanan rengi onunla CARP. Boylece doku ve golgeler durur, ama renk
    #    tonu tamamen track'in rengi olur - kisinin ne giydigi fark etmez.
    roi = canvas[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gray = 0.40 + 0.60 * gray            # koyu bolgeler simsiyah olmasin
    tint = np.dstack([gray * color[0], gray * color[1], gray * color[2]])
    tint = np.clip(tint, 0, 255).astype(np.uint8)

    blended = cv2.addWeighted(roi, 1.0 - alpha, tint, alpha, 0)
    sel = sub.astype(bool)
    roi[sel] = blended[sel]

    # 2) Dis hatti ciz
    contours, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    keep = [c for c in contours if cv2.contourArea(c) >= min_area]
    if keep:
        offset = np.array([[[x1, y1]]], dtype=np.int32)
        cv2.drawContours(canvas, [c + offset for c in keep], -1, color, 2, cv2.LINE_AA)
    return len(keep), (sub.copy() if keep else None)


def draw_remembered(canvas, crop, box, color, alpha=0.35):
    """
    Hatirlanan siluet.

    Siluet HAREKET maskesinden gelir; kisi durursa MOG2 onu arka plana ogrenir
    ve maskede piksel kalmaz -> siluet kaybolur, ekranda yanip soner.

    Cozum: her track'in SON gecerli siluet kirpigi saklanir. Hareket kesilince
    o kirpik guncel kutuya olceklenip DAHA SOLUK cizilir. Soluk olmasi kasitli:
    "bu olculen degil, hatirlanan sekil" demektir.
    """
    if crop is None:
        return 0

    Himg, Wimg = canvas.shape[:2]
    x1 = max(0, int(box[0])); y1 = max(0, int(box[1]))
    x2 = min(Wimg, int(box[2])); y2 = min(Himg, int(box[3]))
    w, h = x2 - x1, y2 - y1
    if w < 3 or h < 3:
        return 0

    sub = cv2.resize(crop, (w, h), interpolation=cv2.INTER_NEAREST)
    sel = sub.astype(bool)
    if not sel.any():
        return 0

    roi = canvas[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gray = 0.40 + 0.60 * gray
    tint = np.clip(np.dstack([gray * color[0], gray * color[1], gray * color[2]]),
                   0, 255).astype(np.uint8)
    roi[sel] = cv2.addWeighted(roi, 1.0 - alpha, tint, alpha, 0)[sel]

    contours, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        offset = np.array([[[x1, y1]]], dtype=np.int32)
        cv2.drawContours(canvas, [c + offset for c in contours], -1, color, 1, cv2.LINE_AA)
    return len(contours)


# ------------------------------------------------------------------ bolge
def zone_rect(shape, cfg):
    """Ekranin ortasindaki ilgi bolgesi (ROI) kutusu."""
    H, W = shape[:2]
    zw = int(W * cfg.ZONE_W_RATIO)
    zh = int(H * cfg.ZONE_H_RATIO)
    cx, cy = W // 2, H // 2
    return (cx - zw // 2, cy - zh // 2, cx + zw // 2, cy + zh // 2)


def rank_by_center(tracks, shape, zone):
    """
    Bolge icindeki track'leri EKRAN MERKEZINE uzakliga gore siralar.

    Donen: [(track, mesafe), ...] en yakindan uzaga.
    Bolge disindakiler listeye girmez.
    """
    H, W = shape[:2]
    cx, cy = W / 2.0, H / 2.0
    zx1, zy1, zx2, zy2 = zone

    inside = []
    for t in tracks:
        tx, ty = box_center(t.as_tuple())
        if not (zx1 <= tx <= zx2 and zy1 <= ty <= zy2):
            continue
        d = float(np.hypot(tx - cx, ty - cy))
        inside.append((t, d))

    inside.sort(key=lambda p: p[1])
    return inside


def draw_zone(canvas, cfg, ranked, zone):
    """Bolgeyi, merkez isaretini ve merkeze en yakin kisileri cizer."""
    H, W = canvas.shape[:2]
    cx, cy = W // 2, H // 2
    zx1, zy1, zx2, zy2 = zone

    dashed_rect(canvas, (zx1, zy1), (zx2, zy2), (110, 110, 110), 2)

    # merkez artisi
    cv2.line(canvas, (cx - 11, cy), (cx + 11, cy), (200, 200, 200), 1)
    cv2.line(canvas, (cx, cy - 11), (cx, cy + 11), (200, 200, 200), 1)
    cv2.circle(canvas, (cx, cy), 4, (200, 200, 200), 1)

    for rank, (t, dist) in enumerate(ranked[:cfg.ZONE_HIGHLIGHT_N]):
        tx, ty = [int(v) for v in box_center(t.as_tuple())]

        # merkezden kisiye cizgi -> "su an bunu takip ediyorum"
        cv2.line(canvas, (cx, cy), (tx, ty), t.color, 2, cv2.LINE_AA)
        cv2.circle(canvas, (tx, ty), 7, t.color, 2, cv2.LINE_AA)

        if rank == 0:
            txt = f"HEDEF ID {t.id}  {dist:.0f}px"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            ty0 = max(th + 8, int(t.as_tuple()[1]) - 8)
            cv2.rectangle(canvas, (tx - tw // 2 - 5, ty0 - th - 7),
                          (tx + tw // 2 + 5, ty0 + 3), t.color, -1)
            lum = 0.114 * t.color[0] + 0.587 * t.color[1] + 0.299 * t.color[2]
            cv2.putText(canvas, txt, (tx - tw // 2, ty0 - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 0) if lum > 140 else (255, 255, 255), 2, cv2.LINE_AA)

    cv2.putText(canvas, f"bolge icinde: {len(ranked)}", (zx1 + 6, zy1 + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1, cv2.LINE_AA)


# ------------------------------------------------------------------ ana cizim
def render(frame, mask, tracks, cfg, fps=0.0, det_count=0, flags="",
           draw_boxes=False, box_only=False):
    """
    Ana cikti goruntusu: siluet + iz + etiket (+ bolge analizi).

    draw_boxes=True : siluetin YANINDA kutu da cizilir (karsilastirmak icin)
    box_only=True   : siluet HIC cizilmez, sadece kutu. Hareket eden nesneyi
                      kutu icine almak istendiginde bu kullanilir; siluet
                      maskeye bagli oldugu icin maske parcalandiginda yanip
                      soner, kutu ise tracker'dan gelir ve kararlidir.
    """
    out = frame.copy()

    for t in tracks:
        color = t.color
        ghost = t.lost > 0          # tahminle yasiyor, gercek olcum yok
        box = t.as_tuple()

        # iz (trail) - gectigi yol
        if len(t.trail) > 1:
            pts = np.array(t.trail, dtype=np.int32)
            for i in range(1, len(pts)):
                cv2.line(out, tuple(pts[i - 1]), tuple(pts[i]), color,
                         max(1, int(3 * i / len(pts))), cv2.LINE_AA)

        # SILUET: hareket eden pikselleri boya + dis hat
        n = 0
        if not box_only:
            if not ghost:
                n, crop = draw_silhouette(out, mask, box, color,
                                          alpha=cfg.SILHOUETTE_ALPHA)
                if crop is not None:
                    t.last_silhouette = crop    # sonraki karelerde lazim olabilir

            # Hareket kesildiyse hafizadaki silueti soluk ciz (yanip sonmesin)
            if n == 0:
                n = draw_remembered(out, getattr(t, "last_silhouette", None), box,
                                    color, alpha=cfg.SILHOUETTE_ALPHA * 0.5)

        # Kutu: box_only ise HER ZAMAN, degilse siluet cikmadiysa veya istenmisse
        if box_only or n == 0 or draw_boxes:
            x1, y1, x2, y2 = [int(v) for v in box]
            kalinlik = 1 if ghost else 2
            cv2.rectangle(out, (x1, y1), (x2, y2), color, kalinlik)
            if box_only and not ghost:
                # Kose isaretleri: kutunun sinirini gozle takip etmeyi kolaylastirir
                k = max(6, min(18, (x2 - x1) // 4))
                for (px, py, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1),
                                         (x1, y2, 1, -1), (x2, y2, -1, -1)):
                    cv2.line(out, (px, py), (px + dx * k, py), color, 3)
                    cv2.line(out, (px, py), (px, py + dy * k), color, 3)

        x1, y1 = int(box[0]), int(box[1])
        label = f"ID {t.id}" + (" ?" if ghost else "")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ly = max(th + 6, y1)
        cv2.rectangle(out, (x1, ly - th - 6), (x1 + tw + 8, ly), color, -1)
        lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
        cv2.putText(out, label, (x1 + 4, ly - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0) if lum > 140 else (255, 255, 255), 1, cv2.LINE_AA)

    ranked = []
    if cfg.ZONE_ENABLED:
        zone = zone_rect(out.shape, cfg)
        ranked = rank_by_center(tracks, out.shape, zone)
        draw_zone(out, cfg, ranked, zone)

    bar = f"FPS {fps:4.1f} | kisi {len(tracks)} | tespit {det_count} | {flags}"
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(out, bar, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out, ranked


# ------------------------------------------------------------------ asamalar
def build_stages(frame, det, tracks, mask, cfg):
    """
    Pipeline'in her adimini ayri bir goruntu olarak uretir.

    det.stages sozlugu detector tarafindan her karede doldurulur.
    """
    s = det.stages
    out = {}

    out["1 Ham kare"] = label_image(frame, "1 - Ham kare (girdi)")

    if "raw" in s:
        # Ham MOG2 ciktisinda golgeler 127 gri tonundadir. Onlari KIRMIZI
        # gostererek "neyi attigimizi" gozle gorunur yapiyoruz.
        raw = s["raw"]
        vis = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        shadow = (raw > 50) & (raw < 200)
        vis[shadow] = (60, 60, 220)
        out["2 MOG2 ham"] = label_image(vis, "2 - MOG2 ham maske (kirmizi = golge)")

    if "binary" in s:
        out["3 Golge atildi"] = label_image(s["binary"], "3 - Golge atildi (esik 200)")

    if "morph" in s:
        out["4 Morfoloji"] = label_image(s["morph"], "4 - OPEN + CLOSE(3x17 dikey)")

    # Aday kutular ve HOG karari
    cand = frame.copy()
    for b in s.get("candidates", []):
        x1, y1, x2, y2 = [int(v) for v in b]
        cv2.rectangle(cand, (x1, y1), (x2, y2), (0, 200, 255), 1)   # sari = aday
    for d in s.get("detections", []):
        x1, y1, x2, y2 = [int(v) for v in d.box]
        col = (0, 230, 0) if d.source.startswith("hog") else (200, 120, 0)
        cv2.rectangle(cand, (x1, y1), (x2, y2), col, 2)
        cv2.putText(cand, f"{d.source} {d.score:.2f}", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    out["5 Adaylar"] = label_image(cand, "5 - Sari=aday  Yesil=HOG onayli  Mavi=hareket")

    # Sadece siluetler, siyah zeminde
    sil = np.zeros_like(frame)
    for t in tracks:
        n, _ = draw_silhouette(sil, mask, t.as_tuple(), t.color, alpha=1.0)
        if n == 0:
            draw_remembered(sil, getattr(t, "last_silhouette", None),
                            t.as_tuple(), t.color, alpha=0.6)
    out["6 Siluet"] = label_image(sil, "6 - Siluetler (her ID ayri renk)")

    return out
