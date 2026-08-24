"""
MOT formatindaki hazir benchmark'lari okur (MOT17, MOT20 ve ayni formati
kullanan diger setler).

NEDEN GEREKLI
    Benchmark algoritmadan bagimsizdir: icinde video + ground truth + metrik
    tanimi vardir, algoritma yoktur. Senin kodun hic degismez; sadece girdi ve
    ground truth borularini benchmark'in formatina baglarsin. Bu dosya o bagi
    kurar.

MOT KLASOR YAPISI
    MOT17-09/
      img1/        000001.jpg, 000002.jpg, ...     <- girdi (numarali dizi)
      gt/gt.txt                                     <- ground truth
      seqinfo.ini                                   <- fps, boyut, kare sayisi

GT.TXT SATIR BICIMI
    frame, id, x, y, w, h, conf, class, visibility
        1,  1, 794, 47, 71, 174,    1,     1,        0.8

    conf       : 1 = dikkate al, 0 = yoksay
    class      : 1 = yaya (pedestrian). Digerleri (arac, bisiklet, oturan kisi...)
                 degerlendirmeye KATILMAZ.
    visibility : kisinin ne kadarinin gorundugu. 1.0 = tamamen acik,
                 0.3 = %70'i kapali. OCCLUSION DOGRUDAN BURADA ETIKETLI.

Calistirma:
    python mot_yukle.py MOT17-09                    # ozet
    python mot_yukle.py MOT17-09 --json cikti.json  # degerlendir.py formatina cevir
"""

import argparse
import configparser
import json
import os

# MOT'ta sinif kodlari. Sadece 1 (yaya) degerlendirilir; digerleri ya baska
# nesne ya da "belirsiz" olarak isaretlenmis bolgelerdir.
PEDESTRIAN = 1

# Occlusion bantlari: visibility sutununa gore. Raporu bu bantlara ayirmak,
# tek bir ortalama skordan cok daha bilgilendiricidir.
BANDS = [
    ("acik",         0.80, 1.01),
    ("kismi kapali", 0.40, 0.80),
    ("agir kapali",  0.00, 0.40),
]


def band_of(vis):
    for name, lo, hi in BANDS:
        if lo <= vis < hi:
            return name
    return BANDS[-1][0]


def read_seqinfo(seq_dir):
    """seqinfo.ini varsa fps / boyut / kare sayisini okur."""
    path = os.path.join(seq_dir, "seqinfo.ini")
    info = {}
    if os.path.exists(path):
        cp = configparser.ConfigParser()
        cp.read(path)
        if cp.has_section("Sequence"):
            s = cp["Sequence"]
            info = {
                "name": s.get("name", os.path.basename(seq_dir)),
                "fps": s.getint("frameRate", fallback=0),
                "frames": s.getint("seqLength", fallback=0),
                "width": s.getint("imWidth", fallback=0),
                "height": s.getint("imHeight", fallback=0),
                "ext": s.get("imExt", ".jpg"),
                "imdir": s.get("imDir", "img1"),
            }
    info.setdefault("name", os.path.basename(seq_dir))
    info.setdefault("imdir", "img1")
    info.setdefault("ext", ".jpg")
    return info


def load_gt(seq_dir, min_visibility=0.0, only_pedestrian=True):
    """
    gt.txt -> {frame_idx: [(x1, y1, x2, y2, visibility, track_id), ...]}

    min_visibility: bu degerin ALTINDAKI kutulari atar. 0.0 = hicbirini atma.

    NOT: MOT kareleri 1'den baslar, bizim degerlendirme 0'dan. Donusum burada
    yapilir - atlanirsa tum kutular bir kare kayar ve IoU'lar dusuk cikar.
    """
    gt_path = os.path.join(seq_dir, "gt", "gt.txt")
    if not os.path.exists(gt_path):
        raise SystemExit(f"gt.txt bulunamadi: {gt_path}")

    frames = {}
    skipped = {"conf": 0, "class": 0, "vis": 0}

    with open(gt_path) as fh:
        for line in fh:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue

            frame = int(float(parts[0]))
            tid = int(float(parts[1]))
            x, y, w, h = (float(v) for v in parts[2:6])

            conf = float(parts[6]) if len(parts) > 6 else 1.0
            cls = int(float(parts[7])) if len(parts) > 7 else PEDESTRIAN
            vis = float(parts[8]) if len(parts) > 8 else 1.0

            if conf == 0:
                skipped["conf"] += 1
                continue
            if only_pedestrian and cls != PEDESTRIAN:
                skipped["class"] += 1
                continue
            if vis < min_visibility:
                skipped["vis"] += 1
                continue

            # MOT 1-tabanli -> 0-tabanli
            frames.setdefault(frame - 1, []).append(
                (x, y, x + w, y + h, vis, tid))

    return frames, skipped


def frame_pattern(seq_dir, info):
    """
    OpenCV numarali goruntu dizisini video gibi okuyabilir. Bu desen dogrudan
    cv2.VideoCapture'a verilebilir - kodda hicbir degisiklik gerekmez:
        python main.py --source "MOT17-09/img1/%06d.jpg"
    """
    return os.path.join(seq_dir, info["imdir"], "%06d" + info["ext"])


def summarize(frames, skipped, info, seq_dir='.'):
    total = sum(len(v) for v in frames.values())
    ids = {b[5] for v in frames.values() for b in v}
    per_band = {name: 0 for name, _, _ in BANDS}
    for boxes in frames.values():
        for b in boxes:
            per_band[band_of(b[4])] += 1

    print("=" * 62)
    print(f"MOT sekansi: {info['name']}")
    print("=" * 62)
    if info.get("width"):
        print(f"  cozunurluk : {info['width']} x {info['height']}")
    if info.get("fps"):
        print(f"  fps        : {info['fps']}   kare: {info.get('frames', '?')}")
    print(f"  etiketli kare : {len(frames)}")
    print(f"  toplam kutu   : {total}")
    print(f"  farkli kisi   : {len(ids)}")
    print()
    print("  Occlusion dagilimi (visibility sutunundan):")
    for name, _, _ in BANDS:
        n = per_band[name]
        pct = 100 * n / max(total, 1)
        bar = "#" * int(pct / 2)
        print(f"    {name:<14} {n:6d}  %{pct:5.1f}  {bar}")
    print()
    print(f"  Atlanan: conf=0 -> {skipped['conf']},  "
          f"yaya degil -> {skipped['class']},  "
          f"visibility esigi -> {skipped['vis']}")
    print()
    print("  Kareleri video gibi okumak icin:")
    print(f"    python main.py --source \"{frame_pattern(seq_dir, info)}\"")
    print("=" * 62)


def to_json(frames, out_path):
    """degerlendir.py'nin bekledigi bicime cevirir: {kare: [[x1,y1,x2,y2], ...]}"""
    data = {str(f): [[int(b[0]), int(b[1]), int(b[2]), int(b[3])] for b in boxes]
            for f, boxes in sorted(frames.items())}
    with open(out_path, "w") as fh:
        json.dump(data, fh)
    n = sum(len(v) for v in data.values())
    print(f"Yazildi: {out_path}  ({len(data)} kare, {n} kutu)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq", help="MOT sekans klasoru, orn: MOT17-09")
    ap.add_argument("--json", default=None, help="degerlendir.py icin gt json yaz")
    ap.add_argument("--min-vis", type=float, default=0.0,
                    help="bu visibility altindaki kutulari at (0.0 = hicbirini atma)")
    ap.add_argument("--band", default=None, choices=[b[0] for b in BANDS],
                    help="sadece bu occlusion bandindaki kutulari yaz")
    args = ap.parse_args()

    info = read_seqinfo(args.seq)
    frames, skipped = load_gt(args.seq, min_visibility=args.min_vis)

    if args.band:
        frames = {f: [b for b in boxes if band_of(b[4]) == args.band]
                  for f, boxes in frames.items()}
        frames = {f: b for f, b in frames.items() if b}
        print(f"Sadece '{args.band}' bandi tutuldu.\n")

    summarize(frames, skipped, info, args.seq)

    if args.json:
        to_json(frames, args.json)


if __name__ == "__main__":
    main()