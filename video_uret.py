"""
Fotograflardan video ureten basit program.

Sana sorar, sen cevaplarsin:
    1. Hangi klasordeki fotograflar?
    2. Kac fps?
    3. Cikti dosyasinin adi ne olsun?

Herhangi bir goruntu klasorunde calisir - CDnet gibi numarali diziler de,
telefondan cikmis rastgele isimli fotograflar da.

Calistirma:
    python video_uret.py                       # soru-cevap
    python video_uret.py dataset/thermal/park  # klasoru bastan ver
    python video_uret.py foto --fps 24 --ad gezi.mp4
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

UZANTILAR = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


# ==================================================================== ffmpeg
def ffmpeg_bul():
    """
    Once sistemdeki ffmpeg'e bakar, yoksa imageio-ffmpeg'in getirdigini kullanir.
    imageio-ffmpeg, ffmpeg ikilisini pip paketi icinde tasir - ayrica kurulum
    gerektirmez.
    """
    yol = shutil.which("ffmpeg")
    if yol:
        return yol
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit("ffmpeg yok.  Kurmak icin:  pip install imageio-ffmpeg")


# ================================================================== dosyalar
def dogal_anahtar(ad):
    """
    Dosya adlarini INSAN gibi siralar.

    Duz siralama alfabetiktir ve sayilari metin sayar:
        foto1, foto10, foto2, foto3 ...      <- yanlis
    Sayi bloklarini gercek sayiya cevirince:
        foto1, foto2, foto3, foto10 ...      <- dogru

    Rastgele isimli fotograflarda bu olmazsa video karisik sirada cikar.
    """
    return [int(p) if p.isdigit() else p.lower()
            for p in re.split(r"(\d+)", ad)]


# Goruntuler cogu zaman dogrudan verilen klasorde degil, bir alt klasorde durur.
# CDnet'te 'input/', baska setlerde 'img/' gibi. Kullanici sekans klasorunu
# gosterdiginde asil kareler yerine ROI.bmp gibi yan dosyalari almamak icin
# once bu adlara bakiyoruz.
ALT_KLASORLER = ("input", "img", "images", "frames", "kareler")


def goruntuleri_bul(klasor):
    """
    Klasordeki goruntu dosyalarini dogal sirada dondurur.

    Klasorun kendisinde az goruntu varken bilinen bir alt klasorde daha cok
    varsa, alt klasoru kullanir.
    """
    if not os.path.isdir(klasor):
        return []

    for alt in ALT_KLASORLER:
        ap = os.path.join(klasor, alt)
        if os.path.isdir(ap):
            icerik = [a for a in os.listdir(ap)
                      if a.lower().endswith(UZANTILAR)]
            dis = [a for a in os.listdir(klasor)
                   if a.lower().endswith(UZANTILAR)
                   and os.path.isfile(os.path.join(klasor, a))]
            if len(icerik) > len(dis):
                klasor = ap
                break

    # Zip'ten cikan klasorler cogu zaman ic ice TEK bir klasor barindirir
    # (OTCBVS'de irw10.zip -> irw10/irw10/000001.jpg). Klasorde hic goruntu
    # yoksa ve icinde tek bir alt klasor varsa ona in. Birden fazla alt klasor
    # varsa hangisi oldugunu bilemeyiz, dokunmayiz.
    for _ in range(4):
        varsa = [a for a in os.listdir(klasor)
                 if a.lower().endswith(UZANTILAR)
                 and os.path.isfile(os.path.join(klasor, a))]
        if varsa:
            break
        altlar = [a for a in os.listdir(klasor)
                  if os.path.isdir(os.path.join(klasor, a))]
        if len(altlar) != 1:
            break
        klasor = os.path.join(klasor, altlar[0])
    adlar = [a for a in os.listdir(klasor)
             if a.lower().endswith(UZANTILAR)
             and os.path.isfile(os.path.join(klasor, a))]
    adlar.sort(key=dogal_anahtar)
    return [os.path.join(klasor, a) for a in adlar]


# Bu adlar liste icin gurultu: ground truth maskeleri video yapmak icin
# istenmez, panel/cikti klasorleri de bizim urettigimiz ara goruntulerdir.
ATLA = ("groundtruth", "cdnet_panel", "ptz_panel", "cikti", "videolar")


def aday_klasorler(kok=".", derinlik=6, en_az=10):
    """
    Yakinda goruntu barindiran klasorleri bulur - kullaniciya oneri sunmak icin.

    Uc filtre var, uctu de yasanmis sorunlardan cikti:

    DERINLIK
        Onceki surum 3 seviye iniyordu ve 'dataset/baseline/highway/input'
        4 seviyede oldugu icin veri setindeki 53 sekansin HICBIRI listede
        gorunmuyordu. Artik 6.

    EN AZ GORUNTU
        Esik 2 iken CDnet sekans klasorleri (icinde sadece ROI.bmp + ROI.jpg
        olan) listeye giriyordu. Kullanici yanlislikla onu secince 2 karelik
        video cikiyordu. 10 ile bu yan dosyalar eleniyor.

    UST KLASORU ATLA
        Bir klasorde de goruntu varsa, alt klasorunde de varsa, ikisi de
        listelenip kafa karistiriyordu ('highway' ve 'highway/input').
        Alt klasor listedeyse ust klasoru gostermiyoruz.
    """
    bulunan = {}
    kok = os.path.abspath(kok)
    for dizin, altlar, dosyalar in os.walk(kok):
        seviye = dizin[len(kok):].count(os.sep)
        if seviye >= derinlik:
            altlar[:] = []
            continue
        altlar[:] = [a for a in altlar
                     if not a.startswith((".", "__")) and a.lower() not in ATLA]
        if os.path.basename(dizin).lower() in ATLA:
            continue
        n = sum(1 for d in dosyalar if d.lower().endswith(UZANTILAR))
        if n >= en_az:
            bulunan[os.path.abspath(dizin)] = n

    # Alt klasoru zaten listedeyse ust klasoru cikar
    sonuc = [(y, n) for y, n in bulunan.items()
             if not any(a != y and a.startswith(y + os.sep) for a in bulunan)]

    sonuc.sort(key=lambda t: (-t[1], t[0]))
    return [(os.path.relpath(y, kok), n) for y, n in sonuc]


def duzenli_dizi_mi(dosyalar):
    """
    Dosya adlari 'onek + ardisik sayi + uzanti' seklinde mi?

    Oyleyse ffmpeg'e desen verebiliriz (in%06d.jpg) - en hizli yol.
    Degilse liste dosyasi uzerinden gitmek gerekir.

    Donen: desen ve baslangic numarasi, ya da None.
    """
    if len(dosyalar) < 2:
        return None
    ilk = os.path.basename(dosyalar[0])
    m = re.match(r"^(\D*)(\d+)(\.\w+)$", ilk)
    if not m:
        return None
    onek, rakam, uzanti = m.groups()
    genislik, basla = len(rakam), int(rakam)

    for i, yol in enumerate(dosyalar):
        beklenen = f"{onek}{basla + i:0{genislik}d}{uzanti}"
        if os.path.basename(yol) != beklenen:
            return None
    return os.path.join(os.path.dirname(dosyalar[0]),
                        f"{onek}%0{genislik}d{uzanti}"), basla


# ==================================================================== uretim
# H.264, renk bilgisini yari cozunurlukte sakladigi icin genislik ve yukseklik
# CIFT olmak zorundadir. Tek sayida kalirsa kodlayici hic kare yazmadan hata
# verir. pad, goruntuyu bozmadan gerekirse 1 piksel kenar ekler.
CIFT = "pad=ceil(iw/2)*2:ceil(ih/2)*2"


def sigdir(img, w, h):
    """
    Goruntuyu w x h karenin icine, oranini bozmadan sigdirir; artan yerlere
    siyah kenar koyar. Kirpmaz - fotografin hicbir parcasi kaybolmaz.
    """
    import cv2
    ih, iw = img.shape[:2]
    olcek = min(w / iw, h / ih)
    yeni = cv2.resize(img, (max(1, int(iw * olcek)), max(1, int(ih * olcek))),
                      interpolation=cv2.INTER_AREA)
    tuval = np.zeros((h, w, 3), np.uint8)
    y0 = (h - yeni.shape[0]) // 2
    x0 = (w - yeni.shape[1]) // 2
    tuval[y0:y0 + yeni.shape[0], x0:x0 + yeni.shape[1]] = yeni
    return tuval


def video_uret(exe, dosyalar, cikti, fps, crf=23, ayni_boy=True):
    """
    Goruntu listesinden video uretir. Donen: (basarili_mi, mesaj).

    IKI YOL VAR
      1. Dosya adlari duzenli bir numarali diziyse (in000001.jpg, ...) ffmpeg'e
         desen verilir. En hizli yol: Python hic kareye dokunmaz.

      2. Adlar duzensizse ya da formatlar karisiksa, kareler Python'da okunup
         ffmpeg'e HAM veri olarak borulanir.

    Neden ikinci yol boyle?
      Once ffmpeg'in 'concat' ozelligi denendi ve iki sekilde bozuktu:
        - Karisik format (jpg + png): concat cozucuyu ortada degistiremiyor,
          PNG'ler SESSIZCE dusuyordu. 7 fotograf -> 5 kare.
        - Son satir tekrari: fazladan kare uretiyordu. 7 fotograf -> 8 kare.
      Ham boru yonteminde boyle bir belirsizlik yok: kac goruntu yazarsan
      videoda tam o kadar kare olur.
    """
    if not dosyalar:
        return False, "Klasorde goruntu yok."

    import cv2
    dizi = duzenli_dizi_mi(dosyalar)
    t0 = time.perf_counter()

    # ---------------------------------------------------- 1. yol: desen
    if dizi:
        desen, basla = dizi
        cmd = [exe, "-y", "-loglevel", "error",
               "-framerate", str(fps), "-start_number", str(basla), "-i", desen,
               "-vf", CIFT, "-c:v", "libx264", "-crf", str(crf),
               "-preset", "veryfast", "-pix_fmt", "yuv420p", cikti]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(cikti):
            son = (r.stderr or "").strip().splitlines()
            return False, son[-1] if son else "bilinmeyen hata"
        yazilan = len(dosyalar)

    # ------------------------------------------------- 2. yol: ham boru
    else:
        ilk = cv2.imread(dosyalar[0])
        if ilk is None:
            return False, f"Ilk goruntu okunamadi: {dosyalar[0]}"
        h, w = ilk.shape[:2]
        w, h = w + w % 2, h + h % 2          # H.264 cift boyut ister

        cmd = [exe, "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
               "-c:v", "libx264", "-crf", str(crf),
               "-preset", "veryfast", "-pix_fmt", "yuv420p", cikti]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        yazilan = 0
        try:
            for yol in dosyalar:
                img = cv2.imread(yol)
                if img is None:
                    continue                  # bozuk dosyayi atla, videoyu bozma
                p.stdin.write(sigdir(img, w, h).tobytes())
                yazilan += 1
            p.stdin.close()
        except (BrokenPipeError, OSError) as e:
            p.kill()
            return False, f"ffmpeg boru hatasi: {e}"
        hata = p.stderr.read().decode("utf-8", "ignore")
        p.wait()

        if p.returncode != 0 or not os.path.exists(cikti):
            son = hata.strip().splitlines()
            return False, son[-1] if son else "bilinmeyen hata"

    sure = time.perf_counter() - t0
    dosyalar = dosyalar[:yazilan] if yazilan else dosyalar

    mb = os.path.getsize(cikti) / 1e6
    return True, (f"{len(dosyalar)} kare -> {len(dosyalar)/fps:.1f} saniye video, "
                  f"{mb:.1f} MB, {sure:.1f} sn'de uretildi")


# =================================================================== arayuz
def sor(soru, varsayilan=None):
    """
    Kullaniciya soru sorar.

    Terminal yoksa (betikten, boru hattindan veya otomasyondan calistirilmissa)
    input() cevap bekleyerek SONSUZA KADAR takilir. Boyle durumlarda soruyu hic
    sormayip varsayilani donduruyoruz.
    """
    ek = f" [{varsayilan}]" if varsayilan is not None else ""
    if sys.stdin is None:
        return str(varsayilan) if varsayilan is not None else ""
    try:
        cevap = input(f"{soru}{ek}: ").strip()
    except EOFError:
        # Girdi bitti (betikten calistirildi, cevap verilmedi): varsayilani kullan.
        # Burada beklemeye devam etmek programi sonsuza kadar kilitler.
        print()
        return str(varsayilan) if varsayilan is not None else ""
    except KeyboardInterrupt:
        print()
        sys.exit(0)
    return cevap or (str(varsayilan) if varsayilan is not None else "")


def klasor_sec(goster=20):
    """
    Kullaniciya klasor sectirir.

    Aday sayisi cok olabilir (veri setinde 57 tane var), hepsini basmak
    okunmaz oluyor. Bu yuzden ilk N tanesi gosteriliyor ve kullanici bir
    metin yazarak listeyi SUZEBILIYOR - 'thermal' yazinca sadece termal
    sekanslar kaliyor.
    """
    print("Yakindaki goruntu klasorleri araniyor...\n")
    tum = aday_klasorler(".")
    if not tum:
        return sor("Goruntu klasorunun yolu")

    adaylar = tum
    while True:
        for i, (yol, n) in enumerate(adaylar[:goster], 1):
            print(f"  {i:2d}) {yol:<52} {n:>6} goruntu")
        if len(adaylar) > goster:
            print(f"  ... ve {len(adaylar) - goster} tane daha")
        print()

        c = sor("Numara sec / suzmek icin kelime yaz / klasor yolu ver", "1")

        if c.isdigit() and 1 <= int(c) <= min(goster, len(adaylar)):
            return adaylar[int(c) - 1][0]

        if os.path.isdir(c):                     # dogrudan yol verildi
            return c

        # Metin girildi: listeyi suz
        suzulmus = [(y, n) for y, n in tum if c.lower() in y.lower()]
        if not suzulmus:
            print(f"\n'{c}' ile eslesen klasor yok, tum liste geri geldi.\n")
            adaylar = tum
        else:
            print(f"\n'{c}' iceren {len(suzulmus)} klasor:\n")
            adaylar = suzulmus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("klasor", nargs="?", help="goruntu klasoru")
    ap.add_argument("--fps", type=int, default=None)
    ap.add_argument("--ad", default=None, help="cikti dosya adi")
    ap.add_argument("--crf", type=int, default=23)
    args = ap.parse_args()

    exe = ffmpeg_bul()
    print("=" * 62)
    print("FOTOGRAFTAN VIDEO URETICI")
    print("=" * 62)

    # --- 1. klasor ---
    klasor = args.klasor or klasor_sec()
    dosyalar = goruntuleri_bul(klasor)
    if not dosyalar:
        raise SystemExit(f"\n'{klasor}' icinde goruntu bulunamadi.\n"
                         f"  Desteklenen: {', '.join(UZANTILAR)}")

    print(f"\nKlasor  : {klasor}")
    print(f"Goruntu : {len(dosyalar)} dosya")
    print(f"Ilk     : {os.path.basename(dosyalar[0])}")
    print(f"Son     : {os.path.basename(dosyalar[-1])}")
    print(f"Siralama: {'duzenli numarali dizi' if duzenli_dizi_mi(dosyalar) else 'karisik isimler (dogal sirada dizilecek)'}")

    # --- 2. fps ---
    if args.fps:
        fps = args.fps
    else:
        print("\nfps = saniyede kac kare. Buyuk deger = hizli ve kisa video.")
        for f in (10, 15, 25, 30):
            print(f"    {f:>3} fps -> {len(dosyalar)/f:6.1f} saniye")
        fps = int(sor("\nfps", 15) or 15)
    fps = max(1, fps)

    # --- 3. cikti adi ---
    if args.ad:
        ad = args.ad
    else:
        # Klasor adi 'input' / 'img' gibi genel bir alt klasorse o adi kullanmak
        # anlamsiz olur - her sekans 'input.mp4' cikardi. Ust klasorun adini al.
        mutlak = os.path.abspath(klasor)
        ad_parcasi = os.path.basename(mutlak)
        if ad_parcasi.lower() in ALT_KLASORLER:
            ust = os.path.basename(os.path.dirname(mutlak))
            if ust:
                ad_parcasi = ust
        onerilen = ad_parcasi + ".mp4"
        ad = sor("Cikti dosya adi", onerilen)
    if not ad.lower().endswith((".mp4", ".mkv", ".avi")):
        ad += ".mp4"

    # Dosya adini komut satirindan verdiyse zaten ne istedigini biliyor;
    # sadece etkilesimli kullanimda onay soruyoruz.
    if os.path.exists(ad) and not args.ad:
        if sor(f"'{ad}' zaten var. Uzerine yazilsin mi? (e/h)", "h").lower() != "e":
            print("Iptal edildi.")
            return

    # --- uret ---
    print(f"\nUretiliyor: {ad}  ({fps} fps)")
    ok, mesaj = video_uret(exe, dosyalar, ad, fps, args.crf)
    print()
    if ok:
        print(f"  TAMAM  {mesaj}")
        print(f"  Dosya  {os.path.abspath(ad)}")
    else:
        print(f"  HATA   {mesaj}")
    print("=" * 62)


if __name__ == "__main__":
    main()
