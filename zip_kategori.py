"""
CDnet arsivinden SADECE istenen kategoriyi cikarir.

NEDEN
    dataset2014.zip acildiginda 3.7 GB yer kaplar. Ama genelde bir seferde tek
    bir kategoriyle calisirsin - ornegin 'thermal' sadece 170 MB. Diskte yer
    darsa tum arsivi acmak hem gereksiz hem de yarida kalip bozuk klasor birakir.

    Bu betik zip'i acmadan icindekileri listeler ve sadece sectigin kategoriyi
    diske yazar.

Calistirma:
    python zip_kategori.py --liste                       # icindekiler + boyutlar
    python zip_kategori.py thermal                       # sadece thermal
    python zip_kategori.py thermal shadow --hedef dataset
"""

import argparse
import os
import shutil
import zipfile


DEFAULT_ZIP = os.path.join(os.path.expanduser("~"), "Downloads", "dataset2014.zip")


def category_index(zf):
    """zip icindeki 'dataset/<kategori>' gruplarini ve boyutlarini cikarir."""
    cats = {}
    for info in zf.infolist():
        parts = info.filename.split("/")
        if len(parts) < 2 or parts[0] != "dataset" or not parts[1]:
            continue
        c = cats.setdefault(parts[1], {"bytes": 0, "files": 0})
        c["bytes"] += info.file_size
        c["files"] += 1
    return cats


def free_space(path):
    try:
        return shutil.disk_usage(os.path.abspath(path)).free
    except OSError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kategori", nargs="*", help="cikarilacak kategori ad(lar)i")
    ap.add_argument("--zip", default=DEFAULT_ZIP)
    ap.add_argument("--hedef", default="dataset", help="cikarilacak klasor")
    ap.add_argument("--liste", action="store_true", help="sadece icindekileri goster")
    args = ap.parse_args()

    if not os.path.exists(args.zip):
        raise SystemExit(f"Arsiv bulunamadi: {args.zip}\n"
                         "  --zip ile yolunu verebilirsin.")

    with zipfile.ZipFile(args.zip) as zf:
        cats = category_index(zf)

        if args.liste or not args.kategori:
            total = sum(c["bytes"] for c in cats.values())
            print(f"Arsiv: {args.zip}")
            print(f"Tamami acilirsa: {total / 1e9:.2f} GB\n")
            print(f"{'kategori':<28}{'MB':>8}{'dosya':>9}   durum")
            print("-" * 60)
            for name in sorted(cats):
                c = cats[name]
                var = os.path.isdir(os.path.join(args.hedef, name))
                print(f"{name:<28}{c['bytes']/1e6:>8.0f}{c['files']:>9}"
                      f"   {'zaten var' if var else '-'}")
            fs = free_space(".")
            if fs is not None:
                print(f"\nDiskte bos yer: {fs / 1e9:.2f} GB")
            return

        unknown = [k for k in args.kategori if k not in cats]
        if unknown:
            raise SystemExit(f"Arsivde yok: {unknown}\n"
                             f"  Mevcut: {sorted(cats)}")

        need = sum(cats[k]["bytes"] for k in args.kategori)
        fs = free_space(".")
        print(f"Cikarilacak: {', '.join(args.kategori)}")
        print(f"Gereken yer : {need / 1e6:.0f} MB")
        if fs is not None:
            print(f"Bos yer     : {fs / 1e9:.2f} GB")
            # %20 pay birak: zip cikarirken gecici dosyalar da yer kaplar ve
            # disk tam dolarsa Windows'un kendisi de sorun yasar.
            if fs < need * 1.2:
                raise SystemExit(
                    "\nYETERSIZ DISK ALANI. Once yer ac, sonra tekrar dene.\n"
                    "  Guvenli ve hizli secenekler:\n"
                    "    pip cache purge          (birkac GB, gerekirse tekrar iner)\n"
                    "    conda clean --all -y     (birkac GB)\n"
                    "  Sonra:  python zip_kategori.py " + " ".join(args.kategori))
        print()

        members = [i for i in zf.infolist()
                   if i.filename.split("/")[:2][1:2] and
                   i.filename.split("/")[0] == "dataset" and
                   i.filename.split("/")[1] in args.kategori]

        os.makedirs(args.hedef, exist_ok=True)
        done = 0
        for info in members:
            # zip icinde 'dataset/thermal/...' -> hedef/thermal/...
            rel = "/".join(info.filename.split("/")[1:])
            if not rel:
                continue
            out = os.path.join(args.hedef, rel)
            if info.is_dir():
                os.makedirs(out, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with zf.open(info) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
            done += 1
            if done % 5000 == 0:
                print(f"  {done}/{len(members)} dosya...", flush=True)

        print(f"\nBitti: {done} dosya -> {args.hedef}/")
        for k in args.kategori:
            print(f"  python cdnet_yukle.py {args.hedef}/{k} --eval")


if __name__ == "__main__":
    main()
