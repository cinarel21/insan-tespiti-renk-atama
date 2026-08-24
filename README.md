# Klasik CV ile İnsan Tespiti + Kişiye Kalıcı Renk Atama

## Gereksinimler

| Paket | Sürüm | Not |
|---|---|---|
| `opencv-contrib-python` | **4.x (5.0 DEĞİL)** | OpenCV 5.0 `HOGDescriptor`'ı kaldırdı |
| `numpy` | herhangi | |
| `scipy` | opsiyonel | yoksa [assignment.py](assignment.py) devreye girer |

> **OpenCV 5 uyarısı:** `HOGDescriptor` OpenCV 5.0'da tamamen kaldırıldı (alt
> modüllerde de yok) — OpenCV 5 klasik dedektörleri bırakıp DNN tabanlılara
> yöneldi. Bu proje bilinçli olarak derin öğrenme kullanmadığı için 4.x gerekir.
> YOLO ortamında (`opencv 5`) çalıştırırsan ne yapman gerektiğini söyleyen bir
> hata alırsın. HOG'suz, sadece hareket tabanlı çalıştırmak için `--no-hog`.

```bash
pip install "opencv-contrib-python<5" numpy scipy
```


YOLO / derin öğrenme **yok**. Sadece klasik görüntü işleme: arka plan çıkarma,
morfoloji, HOG+SVM, NMS, LAB renk histogramı, Hungarian algoritması.

```bash
python main.py --mode yakin    # masa başı webcam (baş + üst gövde)
python main.py                 # uzak / tam boy (varsayılan)
```

## Kamera modu — bunu ilk önce ayarla

Tek eşik seti her mesafede çalışmaz. Kişinin görüntüdeki **büyüklüğü ve duruşu**
farklı varsayımlar ister:

| Mod | Senaryo | `MAX_ASPECT` | `MIN_AREA` | Tam kare HOG |
|---|---|---|---|---|
| `uzak` (varsayılan) | Güvenlik kamerası, tam boy ayakta | 0.90 | 1800 | her 12 karede |
| `orta` | Oda kamerası, 2–4 m | 1.10 | 3500 | her 12 karede |
| `yakin` | Masa başı webcam, baş + üst gövde | **1.90** | 9000 | **kapalı** |

> **Masa başında oturuyorsan `--mode yakin` kullan.** Varsayılan `uzak` modda
> "insan dikeydir" (`w/h ≤ 0.90`) varsayımı geçerlidir; yakında oturan birinin
> omuzları geniştir, `w/h` 1'i geçer, bütün gövde kutusu elenir ve geriye sadece
> dar parçalar (baş, omuz) kalır. Ayrıca `yakin` modda kutular varsayılan açıktır,
> çünkü kadraj sadece üst gövdeyken siluetin sınırı gözle net seçilmiyor.
> HOG tam kare taraması `yakin` modda kapalıdır: tam boy ayakta insana göre
> eğitilmiştir, masa başı kadrajında tetiklenmez, boşuna ~20 ms harcar.

| Tuş | İşlev | Tuş | İşlev |
|---|---|---|---|
| `q` / `ESC` | çıkış | `SPACE` | duraklat |
| `1`–`6` | aşama penceresi aç/kapa | `0` | mozaik (hepsi tek pencerede) |
| `z` | merkez bölgesi aç/kapa | `b` | siluetin yanında kutu da çiz |
| `h` | HOG doğrulama aç/kapa | `m` | MSER aç/kapa |
| `r` | tracker sıfırla | `x` | **arka plan modelini sıfırla** |
| `n` | duraklatılmışken tek kare | `s` | ekran görüntüsü |

### Aşama pencereleri

| Tuş | Pencere | Ne gösterir |
|---|---|---|
| `1` | Ham kare | Girdi |
| `2` | MOG2 ham maske | Kırmızı = gölge sayılan pikseller |
| `3` | Gölge atıldı | Eşik 200 sonrası ikili maske |
| `4` | Morfoloji | OPEN + CLOSE(3×17 dikey) + delik doldurma |
| `5` | Adaylar | Sarı=aday, Yeşil=HOG onaylı, Mavi=sadece hareket |
| `6` | Siluetler | Siyah zeminde, her ID ayrı renkte |

> Sorun ayıklamanın en hızlı yolu bu pencerelerdir: son görüntüde kutu yoksa,
> hata maskede mi, morfolojide mi, HOG'da mı — sırayla bakınca hemen anlaşılır.

```bash
python main.py --tune          # canlı eşik ayar paneli
python main.py --stages        # tüm aşama pencereleri açık başlar
python main.py --no-zone       # merkez bölgesini kapat
python main.py --source 1      # başka kamera
python main.py --source v.mp4  # video dosyası
python selftest.py             # kamerasız doğrulama testi
python selftest.py --show      # testi gözle izle
python metrics.py              # mAP hesabının kendi testi
```

---

## Mimari

```
kamera
  |
  v
[1] MOG2 arka plan çıkarma ------------------> ham maske
       gölge (127) at, OPEN(3x3) gürültü sil,
       CLOSE(3x17 DİKEY) parçaları birleştir
  |
  v
[2] kontur -> merge_fragments ---------------> aday kutular
       baş/gövde/bacak parçaları tek kutuya;
       yan yana iki kişi BİRLEŞMEZ
  |
  v
[3] HOG + SVM doğrulama (sadece adaylarda) --> "bu insan mı?"
    + her 12 karede bir tam kare taraması       (duran kişiler için)
  |
  v
[4] nms_merge -------------------------------> TEK kutu
       örtüşenler silinmez, skorla ağırlıklı
       ortalanır -> titremeyen kutu
  |
  v
[5] Tracker: IoU + mesafe + LAB histogram ---> kalıcı ID
       cost matrix -> Hungarian algoritması
       (global optimal, greedy değil)
  |
  v
[6] ID -> rastgele renk (ColorBook)
```

### Dosyalar

| Dosya | İçerik |
|---|---|
| [boxes.py](boxes.py) | IoU, NMS, `nms_merge`, `merge_fragments` |
| [assignment.py](assignment.py) | Hungarian algoritmasi, saf numpy (scipy yoksa yedek) |
| [detector.py](detector.py) | MOG2 + HOG + MSER hibrit dedektör |
| [tracker.py](tracker.py) | Hungarian eşleştirme, LAB re-id, `ColorBook` |
| [main.py](main.py) | `Config` (tüm eşikler), çizim, ana döngü |
| [metrics.py](metrics.py) | Precision / Recall / AP / mAP@0.5:0.95 |
| [views.py](views.py) | Siluet çizimi, aşama pencereleri, merkez bölgesi |
| [appearance.py](appearance.py) | MSER ile üst/alt giysi bölütleme, görünüş imzası |
| [presets.py](presets.py) | `uzak` / `orta` / `yakin` kamera modu ayarları |
| [test_appearance.py](test_appearance.py) | İmzanın ayırt etme gücü ölçümü |
| [test_yakin.py](test_yakin.py) | Masa başı webcam senaryosu testi |
| [make_video.py](make_video.py) | Sentetik sokak videosu + ground truth üreteci |
| [degerlendir.py](degerlendir.py) | Video üzerinde Precision/Recall/mAP ölçümü |
| [kaydet.py](kaydet.py) | Videoyu ekransız işleyip işaretlenmiş çıktı yazar |
| [cdnet_yukle.py](cdnet_yukle.py) | CDnet benchmark'ı okur, piksel seviyesinde ölçer |
| [mot_yukle.py](mot_yukle.py) | MOT formatlı benchmark'ları okur (MOT17/MOT20) |
| [otb_yukle.py](otb_yukle.py) | OTB sekansları — tek nesne takip başarımı |
| [selftest.py](selftest.py) | Kamerasız uçtan uca doğrulama |

---

## Eski koda göre neler değişti

| Eski kod | Sorun | Yeni çözüm |
|---|---|---|
| Sadece MOG2 | Gölge, ışık, perde = "insan". Kişi durunca kaybolur | MOG2 aday üretir, **HOG+SVM doğrular** |
| `dilate(iterations=3)` | Yan yana iki kişi tek kutuya yapışır | `CLOSE` + **3x17 dikey kernel** — dikeyde birleştirir, yatayda birleştirmez |
| Kutu↔ID eşleşmesi "en yakın ID" ile | Tracker'ın kararını yok sayıyor, iki kutu aynı ID alabiliyor | Tracker doğrudan kutuyu taşıyor |
| Sadece centroid mesafesi | İki kişi yaklaşınca ID takası | **IoU + mesafe + LAB histogram** üçlü maliyet |
| Greedy eşleştirme | Yerel karar, global yanlış | **Hungarian algoritması** (`linear_sum_assignment`) |
| Her tespit anında çizilir | Tek karelik yanlış alarm ID doğurur | `MIN_HITS=3` + onaylanmamış track ilk ıskada silinir |
| Kaybolan kişi = yeni ID + yeni renk | Renk sürekli değişir | **Re-ID bankası**: LAB imzasından tanıyıp eski ID+rengi geri verir |
| Örtüşen kutular temizlenmiyor | Aynı kişiye 2-3 kutu | `nms_merge` ile ağırlıklı ortalama → tek kutu |

---

## Siluet ve merkez bölgesi

Kutu yerine **hareket eden piksellerin kendisi** boyanır ve çevresine kontur
çekilir. İki tasarım kararı:

**Parlaklık koruyan renklendirme.** Düz renk harmanlamak işe yaramaz: yeşil
tişört (60,190,70) + atanan magenta (169,53,232) yarı yarıya karışınca
(109,128,142) yani gri-bej çıkar — zıt renkler karışınca doygunluk ölür ve
"her kişiye ayrı renk" fikri görsel olarak kaybolur. Bunun yerine bölgenin gri
tonu alınıp atanan renkle **çarpılır**: doku ve gölge durur, renk tonu %100
track'in rengi olur.

**Siluet hafızası.** Siluet hareket maskesinden gelir; kişi durursa MOG2 onu
arka plana öğrenir ve siluet kaybolup yanıp söner. Her track'in son geçerli
siluet kırpığı saklanır ve hareket kesilince daha **soluk** çizilir — soluk
olması kasıtlı: "bu ölçülen değil, hatırlanan şekil" demektir. O da yoksa kutuya
düşülür.

**Merkez bölgesi** (`z` tuşu): ekranın ortasında kesikli bir kutu. İçindeki
kişiler ekran merkezine uzaklığa göre sıralanır, en yakın olan `HEDEF` etiketi
ve merkezden çekilen bir çizgiyle vurgulanır. Boyutu `ZONE_W_RATIO` /
`ZONE_H_RATIO` ile veya `--tune` panelinden ayarlanır.

---

## MOG2 ayarları — üç kritik parametre

Bunlar aşama pencerelerinde ölçülerek bulundu, varsayılan değerler değil:

| Parametre | Varsayılan | Bizde | Neden |
|---|---|---|---|
| `learningRate` | -1 (otomatik) | ısınmada -1, sonra **0.010** | Otomatik değer erken karelerde `1/(2×kare)` olur ve çok yüksektir: düz renkli bir gövde ~40 karede arka plana öğrenilir. Sadece küçük sabit değer kullanmak da hatalı — başlangıçta kadrajdaki kişiler modele işlenip **hayalet blob** bırakır. İki fazlı çözüm gerekiyor. |
| `shadowThreshold` | 0.5 | **0.70** | Varsayılan band çok geniş; koyu pantolon ve siyah mont "gölge" damgası yiyip maskeden siliniyordu. Aşama 2'de bacaklar kırmızı görünüyordu. |
| `backgroundRatio` | 0.9 | **0.70** | 0.9'da kutu doluluk %40 (siluet ince bir şerit), 0.70'te %80, 0.60'ta %86. Çok düşürmek hayalet riskini artırır. |

> **Önemli:** Programı **boş sahneyle** başlat. Sen kadrajdayken başlarsan MOG2
> seni arka plan olarak öğrenir; yerinden kalkınca geride kalıcı hayalet kutular
> kalır. Böyle bir durumda kadrajdan çık ve **`x`** tuşuna bas — arka plan modeli
> sıfırdan kurulur. Ölçüm: kişiler 0. kareden itibaren sahnedeyken 4 sahte ID,
> sahne boş başlayınca 2 temiz ID.

---

## Görünüş imzası — MSER'in doğru katmanı

MSER'i **tüm karede** çalıştırmak yanlıştı: "insan nerede?" bilmez, "kararlı
homojen bölge nerede?" bilir ve bir odada bunların çoğu insan değildir. Ölçüm:

| | Kararlı ID | Tespit/kare | Süre |
|---|---|---|---|
| MSER kapalı | **2** (doğru) | 1.53 | 4.9 ms |
| MSER tüm karede | **10** (8'i sahte) | 5.07 | 19.9 ms |

Doğru katman: kişi **bulunduktan sonra**, onun kutusunun **içinde**. Orada baş /
üst giysi / alt giysi temiz şekilde ayrılıyor. [appearance.py](appearance.py)
bunu yapıp her parça için ayrı LAB histogramı tutuyor.

Kazanç ölçüldü ([test_appearance.py](test_appearance.py), eşik 0.38):

| Senaryo | Tek histogram | İki parçalı |
|---|---|---|
| Aynı kişi | 0.000 ✓ | 0.000 ✓ |
| **Aynı tişört, farklı pantolon** | **0.284 → "aynı kişi" ✗** | **0.529 → "farklı kişi" ✓** |
| Farklı tişört, aynı pantolon | 0.863 ✓ | 0.421 ✓ |
| Her şey farklı | 0.909 ✓ | 0.808 ✓ |

Ayrıca histogram artık dikdörtgenden değil gerçek giysi **piksellerinden**
alınıyor, yani kutunun içindeki arka plan imzayı kirletmiyor.

---

## CDnet — gerçek benchmark sonucu

[CDnet 2014](http://changedetection.net/dataset2014) arka plan çıkarma
yöntemlerini ölçmek için tasarlanmış, yayınlanmış bir benchmark. Ground truth'u
piksel maskesi olduğu için pipeline'ın ürettiği maske **kutuya çevrilmeden**
doğrudan karşılaştırılabiliyor.

```bash
python cdnet_yukle.py .                      # bulunan sekansları listele
python cdnet_yukle.py . --eval --save panel  # ölç + karşılaştırma kareleri
```

**`baseline` kategorisi sonucu** (`lr = 0.008`):

| Sekans | Recall | Precision | F1 |
|---|---|---|---|
| highway | 0.970 | 0.861 | **0.911** |
| pedestrians | 0.988 | 0.734 | 0.845 |
| PETS2006 | 0.785 | 0.851 | 0.832 |
| **office** | **0.348** | 0.700 | **0.478** |
| | | | **ort. 0.766** |

`office` diğerlerinin çok altında ve sebebi net — kare aralığına göre recall:

| Kare | Recall | Ne oluyor |
|---|---|---|
| 570–717 | 0.894 | kişi yürüyor |
| 866–1013 | 0.215 | **masaya oturdu** |
| 1162–1605 | 0.16–0.21 | hareketsiz |
| 1902–2049 | 0.709 | tekrar hareket etti |

Ground truth'ta kişi hep orada (piksel sayısı düşmüyor) ama biz %80'ini
kaçırıyoruz: **MOG2 hareketsiz duran kişiyi arka plana öğreniyor.** Bu, arka
plan çıkarmanın temel sınırı — ayarla tamamen çözülmez.

### PTZ — yöntemin çalışma sınırı

`PTZ` kategorisi **hareketli kamerayı** (pan-tilt-zoom) test ediyor. MOG2 tanım
gereği sabit kamera varsayar; bu kategori o varsayımı ihlal ediyor.

| Sekans | Recall | Precision | F1 | PWC |
|---|---|---|---|---|
| continuousPan | 0.951 | 0.026 | 0.050 | 22.5% |
| intermittentPan | 0.889 | 0.055 | 0.104 | 21.7% |
| **twoPositionPTZCam** | 0.927 | **0.312** | **0.467** | **3.2%** |
| zoomInZoomOut | 0.989 | 0.010 | 0.019 | 21.7% |
| | | | **ort. 0.160** | |

Recall neredeyse mükemmel, Precision yerlerde — çünkü kamera kayarken **her
yüksek kontrastlı kenar** (ufuk çizgisi, bina kenarı, ağaç tepeleri) yer
değiştiriyor ve "hareket" sayılıyor. Gerçek hareketli cisimler bu gürültünün
yanında yuvarlama hatası kalıyor.

`twoPositionPTZCam` istisnası öğretici: o sekansta kamera **iki sabit konum
arasında gidip duruyor**, ve duruş anlarında MOG2 çalışıyor. Tek bu yüzden
diğerlerinin 10 katı skor alıyor.

**Bu bir hata değil, belgelenmiş bir sınır.** Kamera hareketliyse arka plan
çıkarma yanlış araçtır; o durumda MOG2'yi kapatıp saf HOG taramasına geçmek
gerekir (`HOG_FULL_EVERY = 1`, `KEEP_UNVERIFIED_MOTION = False`).

### Çalışma zarfı

| Kategori | F1 | Yorum |
|---|---|---|
| **baseline** (sabit kamera) | **0.766** | Yöntemin tasarlandığı koşul |
| **PTZ** (hareketli kamera) | **0.160** | Varsayım ihlal edildi |

Aradaki 5 katlık fark, "sabit kamera gerekir" cümlesinin sayısal karşılığı.

### İki benchmark zıt cevap verdi

`BG_LEARNING_RATE` taraması, benchmark'a körü körüne uymanın tehlikesini
gösteren iyi bir örnek:

| lr | CDnet F1 | sokak mAP | Kararlı ID (gerçek 5) |
|---|---|---|---|
| 0.010 | 0.759 | 0.465 | 6 |
| **0.008** | **0.766** | **0.477** | 7 |
| 0.006 | — | **0.493** | 12 |
| 0.004 | **0.783** | 0.386 | **24** |

`0.004` CDnet'te **en yüksek** skoru veriyor ama takibi çökertiyor: 5 kişilik
sahnede 24 kimlik. Çünkü CDnet **maske kalitesini** ölçüyor — hayaletler orada
birkaç fazla piksel demek; takipte ise her hayalet **ayrı bir kimlik** demek.
`0.006` ise mAP'i en yükseğe çıkarıyor ama mAP kimlik karışmasını hiç
cezalandırmıyor.

Bu projenin hedefi "her kişiye kalıcı renk" olduğu için **ID kararlılığı mAP'ten
önceliklidir**; ikisinde birden kazandıran `0.008` seçildi.

---

## Test videosu ve sayısal değerlendirme

[make_video.py](make_video.py) sentetik bir sokak sahnesi üretir — düz renkli
figürlerle test yanıltıcı olur, o yüzden gerçek zorluklar konuldu: **perspektif,
occlusion, gölge, dokulu giysi, yürüyüş animasyonu, ışık değişimi, sensör
gürültüsü**, ve ilk 35 kare boş (MOG2 ısınması).

### Gerçek görüntüyle test

OpenCV'nin resmi örnek videosu `vtest.avi` (bir avluda yürüyen insanlar, sabit
kamera) bu iş için standarttır. Pip paketiyle gelmez, ayrıca indirilir:

```bash
curl -L -o vtest.avi https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi
```

```bash
python kaydet.py --source vtest.avi --out vtest_sonuc.mp4
```

[kaydet.py](kaydet.py) ekran açmadan işleyip işaretlenmiş çıktı videosu yazar
(`main.py` pencere açar; bu açmaz — rapora koymak veya paylaşmak için).

**Gerçek görüntü sonucu** (768×576, 795 kare, 79 sn):

| | Sentetik `sokak.mp4` | Gerçek `vtest.avi` |
|---|---|---|
| HOG doğrulaması | 19 | **222** |
| Hareket tespiti | 963 | 3236 |
| Kararlı ID | 6 | 17 |
| Hız | 25 ms (~41 FPS) | 57 ms (~17 FPS) |

> HOG oranındaki fark önemli: sentetik çubuk figürler HOG'un aradığı insan
> gradyan desenine benzemez, gerçek görüntüde 10 kat daha sık tetikleniyor.
> Yani sentetik testteki mAP 0.465 bir **alt sınırdır**. Gerçek görüntü daha
> yavaştır çünkü daha çok kişi = daha çok HOG doğrulaması.

### Sentetik sahne

```bash
python make_video.py                       # sokak.mp4 + sokak_gt.json üretir
python main.py --source sokak.mp4          # gözle izle
python degerlendir.py                      # sayısal sonuç
python degerlendir.py --save cikti         # örnek kareleri PNG kaydet
```

Video ground truth kutularını da yazar, böylece [metrics.py](metrics.py) gerçek
mAP hesaplayabilir. **Sonuçlar** (5 yaya, ısınma kareleri hariç, IoU ≥ 0.5):

| Mod | Precision | Recall | F1 | mAP@0.5 | Kararlı ID (gerçek 5) |
|---|---|---|---|---|---|
| `uzak` | 0.720 | **0.601** | **0.655** | **0.465** | 6 |
| `orta` | 0.780 | 0.340 | 0.474 | 0.284 | 3 |
| `yakin` | 0.474 | 0.077 | 0.132 | 0.037 | 1 |

`yakin` modun bu videoda çökmesi **beklenen ve doğru** davranıştır: o mod masa
başı kadrajına göre ayarlıdır (`MIN_AREA=9000`), sokaktaki küçük yayaları eler.
Mod seçiminin ne kadar belirleyici olduğunu gösteriyor.

### Geniş blob bölme

Değerlendirme en büyük recall kaybını gösterdi: yan yana yürüyen kişiler tek
bloba birleşip **tek ID** alıyordu. `merge_fragments` "bir kişinin kopuk
parçaları" ile "yan yana ayrı kişiler"i ayırt edemez.

Çözüm ([`split_wide_blob`](boxes.py)): bir insanın en/boy oranı sınırlıdır. Blob
bundan genişse maskenin **dikey izdüşüm profilindeki vadilerden** bölünür.
`PERSON_ASPECT` taranarak seçildi:

| Ayar | Recall | F1 | mAP@0.5 | Kararlı ID |
|---|---|---|---|---|
| bölme kapalı | 0.557 | 0.637 | 0.466 | 9 |
| **`PERSON_ASPECT=0.35`** | **0.601** | **0.655** | 0.465 | **6** |
| `0.42` | 0.567 | 0.632 | 0.453 | 7 |
| `0.50` | 0.559 | 0.630 | 0.459 | 8 |

Dürüst olmak gerekirse **mAP değişmedi** (0.466 → 0.465). Kazanç recall ve ID
kararlılığında — ki bu projenin hedefi "her kişiye kalıcı bir renk" olduğu için
asıl önemli olan bu. `yakin` modda bölme **kapalıdır**: orada tek kişi zaten
geniştir, açık bırakmak onu ikiye böler.

---

## Ölçülen performans

640 px işleme genişliğinde, sentetik 2 kişilik sahne (`selftest.py`):

```
tespit + takip : p50  4.8 ms    p99  26.1 ms
siluet çizimi  : p50  3.2 ms    p99   5.2 ms
TOPLAM         : p50  8.1 ms    p99  29.9 ms   ->  ~100 FPS
```

p99'daki sıçrama periyodik tam kare HOG taramasıdır (her 12 karede bir).
Aşama pencereleri kapalıyken hesaplanmaz — açmak birkaç ms ekler.

`init` 2 saniye sürer — bu **kasıtlı**. Üç fonksiyonun ilk çağrısı pahalıdır ve
kamera açıldıktan sonra harcanırsa gözle görülür donma yapar:

| İşlem | 1. çağrı | Sonraki |
|---|---|---|
| `cvtColor(BGR2LAB)` (sRGB gamma LUT kurulumu) | **140 ms** | 0.05 ms |
| `hog.detectMultiScale` (iç tampon + iş parçacığı havuzu) | ~170 ms | 19 ms |
| `linear_sum_assignment` | 1 ms | 0.01 ms |

Hepsi kurucularda gürültülü/gerçek boyutlu girdilerle ısıtılıyor. (Sıfır matrisle
ısıtmak **işe yaramaz** — düz görüntüde gradyan olmadığı için HOG gerçek kod
yolunu çalıştırmaz.)

---

## Ayar rehberi — sorun → çözüm

Tüm eşikler [main.py](main.py) içindeki `Config` sınıfında, 640 px genişliğe göre
kalibre edilmiştir. Farklı çözünürlükte alan eşikleri kareyle ölçeklenir.

| Belirti | Ayar | Yön |
|---|---|---|
| Hiç kutu çıkmıyor | `BG_VAR_THRESHOLD` | ↓ (32 → 20) |
| Çok fazla yanlış kutu | `MIN_AREA` | ↑ (1800 → 3000) |
| Gölgeler insan sanılıyor | `HOG_HIT_THRESHOLD` | ↑ (0.0 → 0.3) |
| Gerçek insanlar kaçıyor | `HOG_HIT_THRESHOLD` | ↓ (0.0 → -0.3) |
| Bir kişi 2 kutuya bölünüyor | `FRAG_MAX_Y_GAP` | ↑ (34 → 50) |
| İki kişi tek kutuda birleşiyor | `FRAG_MIN_X_OVERLAP` | ↑ (0.35 → 0.6) |
| ID'ler sürekli değişiyor | `MAX_LOST` | ↑ (20 → 35) |
| İki kişi yaklaşınca ID takası | `W_HIST` | ↑ (0.85 → 1.3) |
| Kutu titriyor | `BOX_ALPHA` | ↓ (0.55 → 0.35) |
| Yavaş çalışıyor | `PROC_WIDTH` ↓ (480), `HOG_FULL_EVERY` ↑ (24) | |
| Kişi geri gelince yeni renk | `REID_HIST_THRESHOLD` ↑, `REID_MAX_AGE` ↑ | |
| `AttributeError: no attribute 'HOGDescriptor'` | OpenCV 5 kullanıyorsun | 4.x kur veya `--no-hog` |
| Tek kişi iki ID alıyor (yakında) | `uzak` modda `w/h ≤ 0.90` filtresi gövdeyi eliyor | `--mode yakin` |
| Kutu kişiden kopup başka yere zıplıyor | HOG, genişletilmiş ROI'de yanlış yerde insan buluyor | `HOG_VERIFY_MIN_IOU` ↑, `HOG_PAD_MAX` ↓ |

En hızlı yol: `python main.py --tune` ile canlı kaydırıcılardan denemek.

---

## Bilinen sınırlar

- **HOG ayakta ve tam görünen insanı sever.** Oturan, eğilen, yarı görünen veya
  kameraya çok yakın kişilerde ıskalar. Bu durumda hareket bazlı düşük skorlu
  tespit devreye girer (`MOTION_ONLY_SCORE`).
- **Sabit kamera gerekir.** MOG2 kamera oynadığında tüm kareyi "hareket" sayar.
  Kamera hareketliyse `HOG_FULL_EVERY = 1` yapıp MOG2'yi devre dışı bırak.
- **Re-id hâlâ mutlak değil.** Üst/alt ayrımı "aynı tişört farklı pantolon"u
  çözüyor, ama baştan aşağı aynı giyinmiş iki kişiyi ayıramaz. Klasik yöntemlerin
  sınırı burasıdır.
- **Siluet hareket maskesine bağlıdır.** Tamamen hareketsiz duran biri maskeden
  düşer; siluet hafızası ve kutu geri dönüşü bunu örter ama gerçek şekil bilgisi
  o an yoktur.
- Sentetik testteki `ortalama aktif kişi 1.52` değeri, boş başlangıç (30 kare),
  ısınma (25 kare) ve senaryodaki kasıtlı kaybolma (26 kare) yüzündendir.

---

## Sıradaki adımlar

1. ~~MSER ile gövde segmentasyonu~~ — **yapıldı**, bkz. [appearance.py](appearance.py).
2. **Kalman filtresi** — şu an sabit hız + EMA var; gerçek Kalman occlusion'da daha
   iyi tahmin eder.
3. ~~mAP ölçümü~~ — **yapıldı**: [make_video.py](make_video.py) ground truth
   üretiyor, [degerlendir.py](degerlendir.py) skorluyor.
4. **Recall'ü yükseltmek** — şu an 0.601. En büyük kayıp uzaktaki küçük yayalar
   (`MIN_AREA` eliyor) ve tam occlusion. Perspektife göre değişen eşik
   (görüntüde aşağıdaki kişi daha büyük olmalı) belirgin kazanç sağlar.
