"""
OTCBVS benchmark koleksiyonunu indirir, acar ve videoya cevirir.

NEDEN
    http://vcipl-okstate.org/pbvs/bench/ sitesinde her veri seti ONLARCA ayri
    zip'e bolunmus (Dataset 05'te 18 tane). Elle tek tek tiklamak yerine
    hepsini tek komutla indirip acmak icin.

SITE NOTU
    Sertifikasi suresi dolmus, https zorlarsan hata verir. http kullaniyoruz
    ve dogrulamayi atliyoruz (verify=False) - sadece bu site icin.

Calistirma:
    python otcbvs_indir.py 05                     # tum Dataset 05
    python otcbvs_indir.py 05 --sadece irw10 irw11
    python otcbvs_indir.py 01 --video --fps 15    # indir, ac, videoya cevir
"""

import argparse
import os
import re
import ssl
import subprocess
import sys
import urllib.request
import zipfile

KOK = "http://vcipl-okstate.org/pbvs/bench/Data"

# Sertifika suresi dolmus; sadece bu site icin dogrulamayi kapatiyoruz.
_CTX = ssl.create_default_context()
_CTX.check_hostname = False
_CTX.verify_mode = ssl.CERT_NONE


def zip_listesi(ds):
    """Veri setinin download.html sayfasindan zip adlarini cikar."""
    url = f"{KOK}/{ds}/download.html"
    with urllib.request.urlopen(url, context=_CTX, timeout=60) as r:
        s = r.read().decode("utf-8", "ignore")
    adlar = re.findall(r'href=["\']([^"\']+\.zip)["\']', s, re.I)
    # aciklamalari da al: [ ad.zip ] (aciklama)
    duz = re.sub(r"<[^>]+>", " ", s)
    aciklama = {}
    for m in re.finditer(r"\[\s*(\S+\.zip)\s*\]\s*\(([^)]{5,300})\)", duz):
        aciklama[m.group(1)] = re.sub(r"\s+", " ", m.group(2)).strip()
    # sirayi koru, tekrari at
    gorulen, sirali = set(), []
    for a in adlar:
        a = os.path.basename(a)
        if a not in gorulen:
            gorulen.add(a)
            sirali.append(a)
    return sirali, aciklama


def indir(ds, ad, hedef):
    yol = os.path.join(hedef, ad)
    if os.path.exists(yol) and os.path.getsize(yol) > 1000:
        return yol, "zaten var"
    url = f"{KOK}/{ds}/{ad}"
    with urllib.request.urlopen(url, context=_CTX, timeout=300) as r, \
         open(yol, "wb") as f:
        while True:
            p = r.read(1 << 20)
            if not p:
                break
            f.write(p)
    return yol, f"{os.path.getsize(yol)/1e6:.1f} MB"


def ac(zip_yolu, hedef):
    ad = os.path.splitext(os.path.basename(zip_yolu))[0]
    cikis = os.path.join(hedef, ad)
    os.makedirs(cikis, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_yolu) as z:
            z.extractall(cikis)
    except zipfile.BadZipFile:
        return None, 0
    n = sum(len(f) for _, _, f in os.walk(cikis))
    return cikis, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", help="veri seti numarasi, ornek: 05")
    ap.add_argument("--sadece", nargs="*", default=None,
                    help="sadece bu zip'leri indir (uzantisiz de olur)")
    ap.add_argument("--hedef", default="otcbvs")
    ap.add_argument("--video", action="store_true", help="acinca videoya da cevir")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--listele", action="store_true", help="sadece icerigi goster")
    args = ap.parse_args()

    ds = args.dataset.zfill(2)
    adlar, aciklama = zip_listesi(ds)
    if not adlar:
        raise SystemExit(f"Dataset {ds} icin zip bulunamadi")

    if args.sadece:
        istenen = {a if a.endswith(".zip") else a + ".zip" for a in args.sadece}
        adlar = [a for a in adlar if a in istenen]

    if args.listele:
        print(f"Dataset {ds} - {len(adlar)} dosya\n")
        for a in adlar:
            print(f"  {a:<16} {aciklama.get(a, '')[:110]}")
        return

    ham = os.path.join(args.hedef, f"ds{ds}")
    os.makedirs(ham, exist_ok=True)
    print(f"Dataset {ds}: {len(adlar)} dosya -> {ham}/\n")

    acilanlar = []
    for a in adlar:
        try:
            yol, durum = indir(ds, a, ham)
        except Exception as e:
            print(f"  {a:<16} INDIRME HATASI: {e}")
            continue
        klasor, n = ac(yol, ham)
        if klasor is None:
            print(f"  {a:<16} {durum:>12}  ZIP BOZUK")
            continue
        acilanlar.append(klasor)
        print(f"  {a:<16} {durum:>12}  -> {n} dosya", flush=True)

    if not args.video:
        print(f"\n{len(acilanlar)} klasor acildi: {ham}/")
        print(f"Video icin:  python video_uret.py {ham}/<klasor> --fps {args.fps}")
        return

    print("\n--- videoya ceviriliyor ---")
    for k in acilanlar:
        ad = os.path.basename(k) + ".mp4"
        cikti = os.path.join(args.hedef, ad)
        r = subprocess.run([sys.executable, "video_uret.py", k,
                            "--fps", str(args.fps), "--ad", cikti],
                           capture_output=True, text=True)
        sat = [l for l in r.stdout.splitlines() if "TAMAM" in l or "HATA" in l]
        print(f"  {ad:<24}{(sat[0].strip() if sat else 'cikti yok')}")


if __name__ == "__main__":
    main()
