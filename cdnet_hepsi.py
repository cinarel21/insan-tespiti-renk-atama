"""
Elde bulunan TUM CDnet kategorilerini sirayla olcer ve tek tabloda ozetler.

Cikti, staj raporuna dogrudan konabilecek "calisma zarfi" tablosudur:
yontem hangi kosulda ne kadar iyi, nerede kiriliyor.

Calistirma:
    python cdnet_hepsi.py                    # dataset/ altindaki her kategori
    python cdnet_hepsi.py --root dataset
    python cdnet_hepsi.py --only baseline dynamicBackground
"""

import argparse
import os
import time

import numpy as np

import cdnet_yukle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="dataset")
    ap.add_argument("--only", nargs="*", default=None, help="sadece bu kategoriler")
    ap.add_argument("--mode", default="uzak")
    ap.add_argument("--limit", type=int, default=0, help="kategori basina kare siniri")
    args = ap.parse_args()

    if not os.path.isdir(args.root):
        raise SystemExit(f"Klasor yok: {args.root}")

    cats = sorted(d for d in os.listdir(args.root)
                  if os.path.isdir(os.path.join(args.root, d)))
    if args.only:
        cats = [c for c in cats if c in args.only]
    if not cats:
        raise SystemExit(f"{args.root} altinda kategori bulunamadi.")

    print(f"Olculecek kategori: {len(cats)}  ->  {', '.join(cats)}\n")

    results = {}
    t0 = time.perf_counter()

    for cat in cats:
        cat_dir = os.path.join(args.root, cat)
        seqs = cdnet_yukle.find_sequences(cat_dir)
        if not seqs:
            print(f"[{cat}] sekans yok, atlandi")
            continue

        print(f"[{cat}] {len(seqs)} sekans isleniyor...", flush=True)
        per_seq = {}
        for s in seqs:
            name = os.path.basename(s.rstrip("/\\"))
            try:
                m = cdnet_yukle.evaluate(s, mode=args.mode, limit=args.limit)
            except SystemExit as e:
                print(f"    {name:<22} atlandi: {e}")
                continue
            per_seq[name] = m
            print(f"    {name:<22} F1 {m['F1']:.3f}   "
                  f"R {m['Recall']:.3f}  P {m['Precision']:.3f}  "
                  f"PWC {m['PWC']:.2f}%", flush=True)
        if per_seq:
            results[cat] = per_seq

    dt = time.perf_counter() - t0

    # ---------------------------------------------------------------- ozet
    print("\n" + "=" * 68)
    print("CDNET CALISMA ZARFI")
    print("=" * 68)
    print(f"{'kategori':<26}{'sekans':>7}{'Recall':>9}{'Prec':>8}{'F1':>8}{'PWC':>10}")
    print("-" * 68)

    rows = []
    for cat, per in results.items():
        f1 = float(np.mean([m["F1"] for m in per.values()]))
        rec = float(np.mean([m["Recall"] for m in per.values()]))
        pre = float(np.mean([m["Precision"] for m in per.values()]))
        pwc = float(np.mean([m["PWC"] for m in per.values()]))
        rows.append((cat, len(per), rec, pre, f1, pwc))

    # En iyiden en kotuye: yontemin nerede calistigini bir bakista gosterir
    for cat, n, rec, pre, f1, pwc in sorted(rows, key=lambda r: -r[4]):
        print(f"{cat:<26}{n:>7}{rec:>9.3f}{pre:>8.3f}{f1:>8.3f}{pwc:>9.2f}%")

    print("-" * 68)
    if rows:
        print(f"{'GENEL ORTALAMA':<26}{'':>7}{'':>9}{'':>8}"
              f"{float(np.mean([r[4] for r in rows])):>8.3f}")
    print("=" * 68)
    print(f"Sure: {dt/60:.1f} dakika")


if __name__ == "__main__":
    main()
