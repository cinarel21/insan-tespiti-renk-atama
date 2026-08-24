"""
Sentetik sokak sahnesi ureteci - test videosu.

Amac: pipeline'i gercekci ZORLUKLARLA sinamak. Duz renkli dikdortgenlerle
yapilan test yaniltici olur; onceki denemelerde ogrendik ki duz renkli bir govde
MOG2 tarafindan arka plana ogreniliyor ve maskede sadece kenari kaliyor.

Bu sahne su zorluklari icerir:
  - PERSPEKTIF      : uzaktaki kisi kucuk, yakindaki buyuk (olcek y'ye bagli)
  - OCCLUSION       : kisiler birbirinin onunden gecer, kutular ust uste biner
  - GOLGE           : her kisinin altinda zemine dusen golge (MOG2'nin golge
                      siniflandirmasi sinanir)
  - DOKU            : giysiler duz renk degil, gurultu dokulu (gercekci)
  - YURUYUS         : bacaklar ve kollar salinir - siluet kare kare degisir
  - ISIK DEGISIMI   : bulut gecisi gibi yavas parlaklik dalgalanmasi
  - SENSOR GURULTUSU: her karede hafif gauss gurultusu
  - BOS BASLANGIC   : ilk 35 kare bos - MOG2 arka plani temiz ogrensin

Calistirma:
    python make_video.py                 # sokak.mp4 uret
    python make_video.py --frames 400    # daha uzun
    python make_video.py --preview       # uretirken izle
"""

import argparse

import cv2
import numpy as np

W, H = 800, 480
HORIZON = 250          # bu y'nin ustu gokyuzu/bina
GROUND_FAR = 300       # en uzak yaya cizgisi
GROUND_NEAR = 470      # en yakin yaya cizgisi

rng = np.random.default_rng(11)


# ------------------------------------------------------------------ arka plan
def build_background():
    """Gokyuzu + binalar + yol + kaldirim. Dokulu, duz degil."""
    bg = np.zeros((H, W, 3), np.uint8)

    # gokyuzu (dikey gradyan)
    for y in range(HORIZON):
        f = y / HORIZON
        bg[y, :] = (int(190 - 30 * f), int(170 - 25 * f), int(150 - 20 * f))

    # binalar
    x = 0
    while x < W:
        bw = int(rng.integers(60, 130))
        bh = int(rng.integers(70, 200))
        top = HORIZON - bh
        col = tuple(int(c) for c in rng.integers(70, 130, 3))
        cv2.rectangle(bg, (x, top), (min(W, x + bw), HORIZON), col, -1)

        # pencereler
        for wy in range(top + 12, HORIZON - 14, 26):
            for wx in range(x + 10, min(W, x + bw) - 12, 22):
                if rng.random() < 0.75:
                    lit = tuple(int(c) for c in rng.integers(120, 210, 3))
                    cv2.rectangle(bg, (wx, wy), (wx + 12, wy + 15), lit, -1)
        x += bw + int(rng.integers(2, 10))

    # kaldirim ve yol
    cv2.rectangle(bg, (0, HORIZON), (W, GROUND_FAR + 20), (108, 112, 118), -1)
    cv2.rectangle(bg, (0, GROUND_FAR + 20), (W, H), (78, 80, 86), -1)

    # kaldirim tasi cizgileri (perspektifli)
    for i in range(0, W + 200, 45):
        cv2.line(bg, (i, GROUND_FAR + 20), (i - 60, H), (92, 94, 100), 1)
    cv2.line(bg, (0, GROUND_FAR + 20), (W, GROUND_FAR + 20), (130, 132, 138), 2)

    # yol serit cizgileri
    for i in range(-40, W, 120):
        cv2.line(bg, (i, H - 40), (i + 55, H - 40), (150, 150, 145), 3)

    # zemin dokusu - duz yuzey MOG2'yi gercekci sinamaz
    noise = rng.normal(0, 7, (H, W, 1)).astype(np.int16)
    bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(bg, (3, 3), 0)


# ------------------------------------------------------------------ yaya
def textured(shape, color, strength=16):
    """Duz renk yerine dokulu yama. Duz renk MOG2 icin patolojik bir durumdur."""
    patch = np.empty(shape, np.uint8)
    patch[:] = color
    n = rng.normal(0, strength, shape[:2] + (1,))
    return np.clip(patch.astype(np.int16) + n.astype(np.int16), 0, 255).astype(np.uint8)


def paste(img, patch, x, y):
    h, w = patch.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(img.shape[1], x + w), min(img.shape[0], y + h)
    if x2 <= x1 or y2 <= y1:
        return
    img[y1:y2, x1:x2] = patch[y1 - y:y2 - y, x1 - x:x2 - x]


def draw_walker(img, w, t):
    """Tek bir yayayi yuruyus fazina gore cizer."""
    gy = w["ground_y"]
    scale = 0.42 + 0.58 * (gy - GROUND_FAR) / (GROUND_NEAR - GROUND_FAR)
    height = int(150 * scale)
    cx = int(w["x"])
    foot = int(gy)

    hw = max(3, int(height * 0.15))          # yari genislik
    head_r = max(3, int(height * 0.11))
    torso_top = foot - height + 2 * head_r
    torso_bot = foot - int(height * 0.44)
    phase = t * w["cadence"] + w["phase"]
    swing = np.sin(phase)

    # --- golge (zemine dusen elips) ---
    sh = img[max(0, foot - 6):foot + 6, max(0, cx - hw * 2):cx + hw * 2]
    if sh.size:
        overlay = img.copy()
        cv2.ellipse(overlay, (cx, foot + 2), (int(hw * 1.9), max(2, int(6 * scale))),
                    0, 0, 360, (30, 30, 34), -1)
        cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)

    # --- bacaklar (yuruyus salinimi) ---
    leg_len = foot - torso_bot
    # Bacaklar ince ve ayrik olmali: birlesirse siluet tek sutun olur ve HOG'un
    # aradigi insan sekli bozulur (HOG bacak ayrimina duyarlidir).
    for side, s in ((-1, swing), (1, -swing)):
        hip_x = cx + int(side * hw * 0.52)
        foot_x = hip_x + int(s * hw * 0.85)
        cv2.line(img, (hip_x, torso_bot), (foot_x, foot),
                 tuple(int(c) for c in w["pants"]), max(2, int(hw * 0.42)))

    # --- govde (dokulu) ---
    tw, th = 2 * hw, max(4, torso_bot - torso_top)
    paste(img, textured((th, tw, 3), w["shirt"]), cx - hw, torso_top)

    # --- kollar ---
    for side, s in ((-1, -swing), (1, swing)):
        ax = cx + side * hw + int(s * hw * 0.5)
        cv2.line(img, (cx + side * hw, torso_top + int(th * 0.15)),
                 (ax, torso_bot - int(th * 0.05)),
                 tuple(int(c) for c in w["shirt"]), max(2, int(hw * 0.45)))

    # --- bas + sac ---
    hy = torso_top - head_r
    cv2.circle(img, (cx, hy), head_r, (148, 168, 192), -1)
    cv2.ellipse(img, (cx, hy - int(head_r * 0.25)),
                (head_r, int(head_r * 0.85)), 0, 180, 360,
                tuple(int(c) for c in w["hair"]), -1)


def walker_box(w):
    """
    Bir yayanin GERCEK (ground truth) kutusu.

    draw_walker ile ayni geometriden turetilir: bas ustunden ayaga, kollarin
    salinim payi dahil. metrics.py bununla mAP hesaplar.
    """
    gy = w["ground_y"]
    scale = 0.42 + 0.58 * (gy - GROUND_FAR) / (GROUND_NEAR - GROUND_FAR)
    height = int(150 * scale)
    hw = max(3, int(height * 0.15))
    cx, foot = int(w["x"]), int(gy)
    return (cx - int(hw * 1.55), foot - height, cx + int(hw * 1.55), foot + 2)


def make_walkers():
    """
    Yaya listesi. Bilerek kurgulanan zorluklar:
      - 2 ve 3 numarali yayalar ZIT yonde ve AYNI derinlikte -> birbirini kapatir
      - 4 numarali yaya sahneden cikip geri girer -> re-id testi
      - farkli derinlikler -> perspektif
    """
    def rnd_color(lo, hi):
        return tuple(int(c) for c in rng.integers(lo, hi, 3))

    return [
        dict(name="A", x=-60, speed=1.9, ground_y=330, shirt=(60, 70, 190),
             pants=(50, 48, 55), hair=(35, 32, 30), cadence=0.34, phase=0.0,
             enter=40, leave=10**9),
        dict(name="B", x=-60, speed=2.6, ground_y=400, shirt=(70, 160, 90),
             pants=(40, 40, 48), hair=(28, 26, 25), cadence=0.30, phase=1.1,
             enter=55, leave=10**9),
        dict(name="C", x=W + 60, speed=-2.4, ground_y=405, shirt=(180, 120, 60),
             pants=(60, 55, 50), hair=(40, 38, 36), cadence=0.31, phase=2.0,
             enter=60, leave=10**9),
        dict(name="D", x=-60, speed=3.1, ground_y=455, shirt=(70, 70, 75),
             pants=(150, 140, 120), hair=(25, 24, 26), cadence=0.28, phase=0.6,
             enter=90, leave=10**9),
        dict(name="E", x=W + 60, speed=-1.7, ground_y=345, shirt=(190, 90, 170),
             pants=(45, 45, 52), hair=(60, 50, 45), cadence=0.33, phase=3.0,
             enter=130, leave=10**9),
    ]


# ------------------------------------------------------------------ uretim
def render_frame(i, bg, walkers):
    img = bg.copy()

    # Uzaktakini once ciz: yakindaki uzaktakini KAPATIR (occlusion)
    active = [w for w in walkers if i >= w["enter"] and -120 < w["x"] < W + 120]
    for w in sorted(active, key=lambda a: a["ground_y"]):
        draw_walker(img, w, i)

    # Ground truth: kisi kadraj ICINDE mi? Yarisi disaridaysa sayma.
    gt = [walker_box(w) for w in active
          if 0 <= (walker_box(w)[0] + walker_box(w)[2]) / 2 <= W]

    for w in walkers:
        if i >= w["enter"]:
            w["x"] += w["speed"]

    # Isik degisimi: yavas gecen bulut
    gain = 0.88 + 0.16 * (0.5 + 0.5 * np.sin(i * 0.017))
    img = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)

    # Sensor gurultusu
    img = np.clip(img.astype(np.int16) +
                  rng.normal(0, 3.0, img.shape).astype(np.int16), 0, 255).astype(np.uint8)
    return img, gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="sokak.mp4")
    ap.add_argument("--frames", type=int, default=360)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--gt", default="sokak_gt.json",
                    help="ground truth kutulari (mAP olcumu icin)")
    args = ap.parse_args()

    bg = build_background()
    walkers = make_walkers()

    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, (W, H))
    if not writer.isOpened():
        print("Video yazici acilamadi.")
        return 1

    peak = 0
    truth = {}
    for i in range(args.frames):
        # Ilk 35 kare BOS: MOG2 arka plan modelini temiz ogrensin.
        # Kadrajda kisi varken baslamak, yerlerinden ayrilinca hayalet blob birakir.
        frame, gt = render_frame(i, bg, walkers)
        truth[i] = [[int(v) for v in b] for b in gt]
        peak = max(peak, len(gt))
        writer.write(frame)
        if args.preview:
            cv2.imshow("sokak", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    writer.release()
    if args.preview:
        cv2.destroyAllWindows()

    import json
    with open(args.gt, "w") as fh:
        json.dump(truth, fh)

    print(f"Uretildi: {args.out}")
    print(f"  {W}x{H}  {args.frames} kare  {args.fps} fps  "
          f"({args.frames / args.fps:.1f} sn)")
    print(f"  {len(walkers)} yaya, ayni anda en fazla {peak} kisi")
    print(f"  ilk 35 kare bos (MOG2 isinmasi icin)")
    print(f"  ground truth: {args.gt}  ({sum(len(v) for v in truth.values())} kutu)")
    print()
    print("Calistir:")
    print(f"  python main.py --source {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
