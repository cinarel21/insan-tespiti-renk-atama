# Kurulum ve İlk Çalıştırma

Bu dosya **projeyi hiç görmemiş biri** için. Sıfırdan çalışır hale getirmenin adımları.
Projenin ne yaptığını ve nasıl çalıştığını öğrenmek için [README.md](README.md) dosyasına
bak — orası teknik anlatım.

---

## Proje nedir

Gündüz kamera görüntüsünde insanları tespit edip **her birine kalıcı bir renk** atar.
Kişi kareden çıkıp geri gelse bile aynı rengi ve aynı ID'yi alır.

**Kısıt:** YOLO ve derin öğrenme yok. Sadece klasik görüntü işleme — arka plan çıkarma
(MOG2), morfoloji, HOG+SVM, MSER, LAB histogramları, Hungarian eşleştirme.

---

## 1. Python

Python **3.9 – 3.12** gerekiyor. Kontrol et:

```bash
python --version
```

Yoksa [python.org](https://www.python.org/downloads/) üzerinden kur. Windows'ta kurulum
sırasında **"Add Python to PATH"** kutusunu işaretle.

---

## 2. Bağımlılıklar

```bash
pip install -r requirements.txt
```

### En sık yapılan hata — bunu oku

İki şeye dikkat et, ikisi de bu projede başımıza geldi:

**OpenCV 5 kurma.** OpenCV 5, `HOGDescriptor`'ü kaldırdı. Bu proje bilinçli olarak derin
öğrenme kullanmadığı için HOG+SVM'e muhtaç. `requirements.txt` içindeki `<5` kısıtını
kaldırma.

**İki OpenCV paketini birlikte kurma.** `opencv-python` ve `opencv-contrib-python` aynı
`cv2` klasörünü paylaşır. İkisi birden kurulunca sonra kurulan diğerinin üzerine yazar ve
hangisinin aktif olduğu belirsizleşir. `opencv-contrib-python` tek başına yeterli.

Kurulum bittikten sonra doğrula:

```bash
python -c "import cv2; print(cv2.__version__, hasattr(cv2,'HOGDescriptor'))"
```

**`4.x.x True`** görmelisin. `5.x` veya `False` görüyorsan:

```bash
pip uninstall -y opencv-python opencv-contrib-python
```

```bash
pip install "opencv-contrib-python<5"
```

İki komut da şart — 5.x kurulurken `cv2` klasörünün üzerine yazdığı için sadece kaldırmak
eskisini geri getirmez. Kurulum sırasında **Ctrl+C ile kesme**, yarım kalırsa
`No module named 'cv2.load_config_py3'` hatası alırsın.

---

## 3. Her şey yerinde mi

```bash
python selftest.py
```

Sentetik bir sahne üretip pipeline'ı baştan sona çalıştırır, kamera gerekmez. Rapor basar:
kaç ID üretildi, renkler sabit kaldı mı, re-ID çalıştı mı.

Diğer testler — beşi de hatasız bitmeli:

```bash
python test_yakin.py
```

```bash
python test_appearance.py
```

```bash
python assignment.py
```

```bash
python metrics.py
```

---

## 4. İlk çalıştırma — canlı kamera

```bash
python main.py
```

**Masa başındaysan** (kameraya yakın oturuyorsan, sadece baş ve üst gövde görünüyorsa)
mutlaka mod değiştir:

```bash
python main.py --mode yakin
```

Varsayılan `uzak` modu tam boy ayakta insan varsayar. Yakında oturunca omuzlar geniş
göründüğü için gövde elenir ve tek kişi iki ID alabilir.

### İlk saniyelerde ne yapmalı

Program başlarken **kadrajda olma**. MOG2 arka plan modelini kurarken oradaysan seni arka
plan olarak öğrenir, sonra kalktığında geride hayalet kutular kalır. Yanlışlıkla
kadrajdayken başlattıysan `x` tuşuna bas — model sıfırlanır.

### Tuşlar

| Tuş | Ne yapar |
|---|---|
| `q` | çık |
| `x` | arka plan modelini sıfırla |
| `k` | kutu modu (siluet ↔ kutu) |
| `b` | siluetin yanında kutu da çiz |
| `1`–`6` | aşama pencereleri (`2` = MOG2 ham maske, en öğreticisi) |
| `0` | tüm aşamalar tek mozaikte |
| `z` | merkez bölgesi aç/kapa |
| `m` | MSER aç/kapa |
| `h` | HOG doğrulama aç/kapa |
| `r` | tracker'ı sıfırla |
| boşluk | duraklat |

### Faydalı bayraklar

Siluet çizmez, sadece kutu — hareket eden nesneyi kutu içine alır:

```bash
python main.py --kutu
```

Kamera yerine video dosyası:

```bash
python main.py --source video.mp4
```

2026-08-24'te eklenen iki davranışı kapatır (kenar kanıtı, kutu kararlılığı),
karşılaştırma için:

```bash
python main.py --eski
```

---

## 5. Veri seti — benchmark için

Canlı kamera için veri setine gerek yok. Ölçüm yapacaksan lazım.

Proje **CDnet 2014** ile değerlendiriliyor: 11 kategori, 53 sekans, piksel seviyesinde
ground truth maskeleri.

**İndirme:** [changedetection.net](http://changedetection.net/) → Dataset 2014
(`dataset2014.zip`, ~3.85 GB)

Zip'i `Downloads` klasörüne koy, sonra **seçmeli** çıkar — tamamını açmana gerek yok:

```bash
python zip_kategori.py baseline shadow
```

Kategoriler: `baseline`, `badWeather`, `cameraJitter`, `dynamicBackground`,
`intermittentObjectMotion`, `lowFramerate`, `nightVideos`, `PTZ`, `shadow`, `thermal`,
`turbulence`

> **Disk uyarısı:** 318.718 küçük dosya. Veri 3.96 GB ama NTFS'te blok artığı yüzünden
> diskte daha fazla yer kaplar. Tamamını açmadan önce **en az 20 GB** boş alan olduğundan
> emin ol.

### Ölçüm

Tek sekans, canlı izleyerek:

```bash
python cdnet_yukle.py dataset/baseline/highway --eval --show --delay 40
```

Dört panel açılır: **girdi | senin maske | ground truth | fark**. Dördüncü panelde yeşil =
doğru, kırmızı = yanlış pozitif, sarı = kaçırılan.

Tüm kategoriler:

```bash
python cdnet_hepsi.py --root dataset
```

Kutu seviyesinde mAP:

```bash
python map_olc.py dataset/baseline/pedestrians
```

---

## 6. Video üretme

Görüntü dizisini videoya çevirir (ffmpeg ile, hızlı):

```bash
python video_yap.py dataset/baseline --fps 15
```

Herhangi bir fotoğraf klasöründen video — soru-cevap şeklinde, bağımsız çalışır:

```bash
python video_uret.py
```

---

## Dosya haritası

| Dosya | Ne yapar |
|---|---|
| **main.py** | Canlı kamera döngüsü, ayarlar (`Config`), tuşlar |
| **detector.py** | MOG2 + morfoloji + HOG doğrulama → aday kutular |
| **tracker.py** | Hungarian eşleştirme, kalıcı renk, re-ID |
| **appearance.py** | Kişinin görünüş imzası (üst/alt giysi LAB histogramı) |
| **boxes.py** | Kutu matematiği, IoU, NMS, parça birleştirme |
| **views.py** | Çizim: siluet, kutu, aşama pencereleri, mozaik |
| **edges.py** | Sobel + Frei-Chen kenar operatörleri |
| **assignment.py** | Hungarian algoritması (scipy yoksa devreye girer) |
| **presets.py** | `uzak` / `orta` / `yakin` kamera modları |
| **metrics.py** | Piksel ve kutu metrikleri |
| | |
| **cdnet_yukle.py** | CDnet değerlendirme + 4 panel izleme |
| **cdnet_hepsi.py** | Tüm kategorileri tarar |
| **map_olc.py** | Kutu seviyesinde mAP |
| **degerlendir.py** | Kendi etiketlediğin videoda ölçüm |
| **mot_yukle.py**, **otb_yukle.py** | MOT17 / OTB veri seti okuyucu |
| **zip_kategori.py** | CDnet zip'inden seçmeli çıkarma |
| | |
| **video_yap.py** | CDnet dizilerini videoya çevirir |
| **video_uret.py** | Herhangi bir fotoğraf klasöründen video (bağımsız) |
| **kenar_video.py** | Sobel vs Frei-Chen karşılaştırma videosu |
| **kaydet.py** | Videoyu işleyip işaretlenmiş çıktı yazar |
| | |
| **flir_video.py**, **flir_esli.py** | FLIR ADAS termal veri seti araçları |
| **osu_ct_video.py**, **osu_video.py** | OTCBVS termal veri seti araçları |
| | |
| **selftest.py** | Sentetik sahnede uçtan uca test |
| **test_yakin.py**, **test_appearance.py** | Birim testler |

---

## Sorun giderme

| Belirti | Sebep ve çözüm |
|---|---|
| `No module named 'cv2'` | `pip install "opencv-contrib-python<5"` |
| `No module named 'cv2.load_config_py3'` | Kurulum yarıda kesilmiş. Kaldırıp tekrar kur, Ctrl+C yapma. |
| `HOGDescriptor` yok | OpenCV 5 kurulu. Yukarıdaki iki komutu çalıştır. |
| Kamera açılmıyor | `--source 1` dene (ikinci kamera). Başka uygulama kamerayı kullanıyor olabilir. |
| Tek kişi iki ID alıyor | Yanlış mod. `--mode yakin` dene. |
| Kutular her yerde | Arka plan modeli bozulmuş. `x` tuşuna bas. |
| Hayalet kutular | Sen kadrajdayken başlatılmış. `x` tuşuna bas. |
| Çok yavaş | `--no-hog` ile HOG'u kapat, ya da `--width 480` ile çözünürlük düşür. |

Daha ayrıntılı ayar rehberi README.md içinde "Ayar rehberi — sorun → çözüm" başlığında.
