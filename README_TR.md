# Standart U-Net ile NIR damar segmentasyonu

Bu paket **egitim kodudur**; kendi damar verinizle egitilmis agirlik dosyasi degildir.
Goruntulerinizi bilgisayarinizda kullanarak modeli egitir, en iyi agirliklari kaydeder
ve egitimde kullanilmayan test goruntulerinde Dice/IoU hesaplar.

## 1. Beklenen veri

```text
final_dataset/
  preprocessed_images/
    sample_001.png
    sample_002.png
  masks/
    sample_001.png
    sample_002.png
  nir_images/                # ham goruntuler; istege bagli
  dataset                   # CSV/XLSX vb. tablo; otomatik okunmaz
```

Goruntu ile maskenin dosya govdesi ayni olmali. Uzanti farkli olabilir.
`sample_001_image.png` / `sample_001_mask.png` gibi yaygin son ekler de eslestirilir.
Kod eksik eslesme, tekrarlanan ad veya ayni goruntunun farkli adli kopyasinda durur;
dosyalar sessizce atlanmaz. Farkli bir adlandirma varsa hata mesajindaki ornekleri
kontrol edin. Dosya adlariniz bilinmedigi icin bu eslestirme kendi verinizde henuz
dogrulanmadi. Alt klasorlerde bile dosya govdeleri benzersiz olmali.

**Maske siniflari:** 0 = arka plan, 1 = kol (damar disindaki kol pikselleri),
2 = damar. Maskeler tek kanalli ve sadece 0/1/2 degerlerini icermeli.
Palette PNG kabul edilir; goruntu programinda koyu gorunmesi normaldir.
RGB renkli veya 0/255 ikili maskeler otomatik cevrilmez. Maskeye CLAHE/blur,
normalizasyon veya `/255` uygulanmaz. Maske yeniden boyutlandirmada nearest-neighbor
kullanilir; sinif ID'leri korunur.

Goruntu 8-bit gri tonlamaya cevrilir ve 0..1 araligina normalize edilir.
Giris **1 x 512 x 512**; cikis **3 x 512 x 512** logit haritasidir.
Uc cikis sinifi, RGB giris kanali anlamina gelmez. Nihai maske argmax ile alinir.
512x512'ye dogrudan yeniden boyutlandirma yapilir. Oranlari farkli goruntuler
geometrik olarak esneyebilir; tum deneylerde ayni yontemi kullanin.

## 2. Kurulum (Windows / VS Code terminali)

ZIP'i acin, terminali `train_unet.py` ile ayni klasorde acin.
Mevcut CUBITAL/TensorFlow ortami yerine ayri bir ortam onerilir:

```powershell
conda create -n vein_unet python=3.11 -y
conda activate vein_unet
python -m pip install -r requirements.txt
```

VS Code'da Python interpreter olarak `vein_unet` ortamindaki Python'u secin.
CPU ile de calisir. NVIDIA GPU'nuz varsa CUDA uyumlu PyTorch kurulumu icin
[resmi kurulum secicisini](https://pytorch.org/get-started/locally/) kullanin;
CUDA paketi donaniminiza gore degistigi icin burada sabitlenmedi.

```powershell
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

## 3. Once veri kontrolu

Asagidaki yolu bilgisayarinizdaki **gercek final_dataset yoluyla** degistirin.
Gorselden ust klasorun tam yolu bilinmiyor; bu yol ornektir.

```powershell
python train_unet.py --data-root "C:\Users\aysen\Desktop\data_set\final_dataset" --check-only --output "runs\data_check"
```

Bu islem goruntu/maske eslesmelerini, maske degerlerini, boyutlari, kopyalari,
sinif dagilimini ve bolmeleri kontrol eder. Egitim yapmaz. Damar icermeyen
maskeler negatif ornek olarak tutulur; her bolmede damarli ornek de bulunmalidir.

## 4. Egit + en iyi modeli kaydet + test et

```powershell
python train_unet.py --data-root "C:\Users\aysen\Desktop\data_set\final_dataset" --output "runs\unet_baseline"
```

Tek komut tum akisi tamamlar. `DATA_ROOT` sabitini kendi yolunuzla degistirirseniz
VS Code'da Run Python File ile de baslatabilirsiniz. Terminal komutu daha aciktir.

Varsayilanlar:

| Ayar | Deger |
|---|---|
| Mimari | 4 seviyeli standart U-Net, attention/pretrained encoder yok |
| Kanal sayilari | 64, 128, 256, 512, 1024 |
| Convolution | 3x3, padding=1, ReLU; her blokta iki convolution |
| Down / up | MaxPool2d / ConvTranspose2d; skip concatenation |
| Train / validation / test | yaklasik %70 / %15 / %15 |
| Random seed | 42 |
| Boyut | 512 x 512 |
| Batch size | 2 |
| Epoch ust siniri | 50 |
| Optimizer / LR | Adam / 0.0001 |
| Loss | CrossEntropy + foreground soft Dice loss |
| Augmentation | yalnizca train'de %50 yatay yansitma; goruntu ve maskeye birlikte |
| Model secimi | en yuksek validation damar Dice |
| Early stopping | 10 epoch iyilesme yoksa durur |
| Cihaz | CUDA varsa GPU; aksi halde CPU |

Bu, orijinal makaledeki kirpilmis valid convolution yerine **same-padding U-Net**
uyarlamasidir; giris ve cikis boyutlari aynidir. Batch normalization eklenmedi.
CUDA'da mixed precision kullanilir. CPU'da float32 kullanilir.
Loss'ta kol ve damar soft Dice ortalamasi kullanilir; arka plan Dice loss'a katilmaz.
Test/validation skorunda ise ayrik argmax maskeleri kullanilir.

Ham NIR ile denemek icin yeni bir deney klasoru secin:

```powershell
python train_unet.py --data-root "C:\Users\aysen\Desktop\data_set\final_dataset" --image-folder nir_images --output "runs\unet_raw"
```

Kod CLAHE veya Gaussian blur'u tekrar uygulamaz. `preprocessed_images` hazir
islenmis kabul edilir; `nir_images` secilirse sadece gri donusum, resize ve /255 yapilir.
Iki deneyde ayni veri/grup, seed ve bolme oranlarini kullanin. Kisi bazli bolme
kullandiginizda iki klasorun adlarini karsilayan CSV dosyalari kullanin.

## 5. Ayni kisinin goruntuleri: veri sizmasini onleyin

Varsayilan bolme **goruntu bazlidir**. Ayni kisinin birden fazla goruntusu varsa,
train ve test'e karismalari yeni kisilere genelleme sonucunu iyimser gosterebilir.
Gercek kisi kimlikleriyle `groups.csv` olusturun:

```csv
image,group
sample_001.png,person_01
sample_002.png,person_01
sample_003.png,person_02
```

CSV her goruntuyu kapsamalidir. Tum goruntuler ayni kisiden geliyorsa kisi bazli
genelleme testi yapilamaz. En az 3 grup gerekir; anlamli degerlendirme icin
daha fazla bagimsiz kisi gerekir. Kisi kimligi varsa oturum yerine kisi kullanin.
Kimlikler bilinmiyorsa dosya adindan tahmin etmeyin.

```powershell
python train_unet.py --data-root "C:\Users\aysen\Desktop\data_set\final_dataset" --groups-csv "groups.csv" --output "runs\unet_subject_split"
```

Oranlar grup sayisina gore uygulanir. Gruplarin goruntu sayilari farkliysa
goruntu sayisinda tam %70/%15/%15 elde edilmez. Her grubun tum goruntuleri tek
bolmede tutulur. Mevcut `dataset` tablosu otomatik kullanilmaz; sutunlari ve
kisi kimligi eslestirmeleri kontrol edilmeden grup cikarmak guvenilir olmaz.

## 6. Sonuclari nereden okuyacaksiniz?

| Dosya | Icerik |
|---|---|
| `best_model.pt` | En iyi validation damar Dice'a sahip agirliklar, mimari ayarlari, sabit bolme listesi |
| `test_metrics.json` | Ana test sonuclari; her sinifin Dice/IoU/precision/recall ve TP/FP/FN'i |
| `test_per_image.csv` | Her test goruntusunun ayri Dice/IoU/precision/recall degeri |
| `training_history.csv` | Epoch bazli train/validation loss, damar Dice/IoU/precision/recall |
| `training_curves.png` | Loss, damar Dice, IoU, precision ve recall grafikleri |
| `splits.csv` | Hangi goruntu train/val/test'e ayrildi |
| `data_check.json` | Kontrol ozeti, sinif dagilimi, bolme sayilari |
| `config.json` | Deney ayarlari ve PyTorch surumu |
| `test_predictions/` | Tum test tahmin maskeleri ve ilk 12 ornegin yan yana gorselleri |

**Ana skor:** `test_metrics.json` icindeki `vein.dice` ve `vein.iou`.
1'e yaklastikca daha iyi, 0'a yaklastikca daha kotu eslesme demektir.

### Confusion matrix (karisiklik matrisi)

`test_metrics.json` icindeki `confusion_matrix_rows_true_columns_pred` matrisi,
gercek etiketleri satirlarda, model tahminlerini sutunlarda gosterir. Satir ve
sutun sirasi `background`, `arm`, `vein` seklindedir. Ornegin satir `vein`,
sutun `arm` hucre sayisi, gercekte damar olan fakat kol olarak tahmin edilen
piksel sayisidir. Diyagonal hucreler dogru siniflandirilmis pikselleri;
diyagonal disindaki hucreler karistirilan pikselleri gosterir.

Sinif bazinda degerlendirme, ilgili sinifi pozitif ve diger siniflari negatif
kabul eder. Bu nedenle damar icin diyagonal hucre TP, damar sutunundaki diger
hucrelerin toplami FP, damar satirindaki diger hucrelerin toplami FN'dir.
Matris test goruntulerindeki piksel sayilarini toplayarak olusturulur; tek bir
goruntu icin ayni matris `test_per_image.csv` skorlarinin hesabinda kullanilir.

- TP: gercekte damar olup damar tahmin edilen piksel.
- FP: gercekte damar olmayip damar tahmin edilen piksel.
- FN: gercekte damar olup modelin kacirdigi piksel.
- Dice = 2TP / (2TP + FP + FN).
- IoU = TP / (TP + FP + FN).
- Precision = TP / (TP + FP); damar tahminlerinin ne kadarinin dogru oldugunu gosterir.
- Recall = TP / (TP + FN); gercek damar piksellerinin ne kadarinin bulundugunu gosterir.

Ana skorlar tum test piksellerinin TP/FP/FN sayilarindan hesaplanir;
goruntu bazli skorlarin aritmetik ortalamasi degildir. Global metrik buyuk
damar alanli goruntulere daha fazla agirlik verir; CSV'yi de inceleyin.
Bir metrik icin payda sifirsa skor `null`/bos olarak yazilir; otomatik 1
verilmez. Damar yokken yanlis damar tahmini varsa Dice/IoU ve precision 0,
recall ise tanimsiz olur.
Siniflar ayri ayri degerlendirilir; `foreground_mean_*` kol ve damari kapsar.
Arka planin yuksek skoru damar basarisinin yerine kullanilmamalidir.
Ana skorlar orijinal cozunurlukte degil, secilen 512x512 cozunurluktedir.
IoU ayni TP/FP/FN icin Dice / (2 - Dice) olur; bunu goruntu ortalamalarina
uygulamak her zaman dogru degildir.

Tahmin maskeleri 0/1/2 PNG olarak kaydedilir; gorsel programinda siyaha yakin
gorunebilir. `_preview.png` dosyalari renklendirilmis inceleme gorselleridir.

## 7. Kayitli modeli yeniden test et

```powershell
python train_unet.py --data-root ".\final_dataset" --output ".\runs\unet_baseline" --test-only
```

Checkpoint icindeki ayni test listesi ve mimari/boyut ayarlari kullanilir;
yeni veri bolmesi yapilmaz. Test raporlari yeniden yazilir. Veri klasorunu
tasiyabilirsiniz, ancak icindeki goreli yollar ve dosya icerikleri ayni kalmalidir.
Bu secenek yeni harici veri kumesinde genel inference komutu degildir.

## 8. Bellek / hiz

GPU bellegi yetmezse once `--batch-size 1` deneyin. CPU'da 512x512 ve 64 taban
kanalli U-Net yavas olabilir. Akisin calistigini gormek icin:

```powershell
python train_unet.py --data-root "C:\Users\aysen\Desktop\data_set\final_dataset" --size 256 --base-channels 32 --batch-size 1 --epochs 2 --output "runs\smoke_local"
```

Bu hizli deneme mimari genisligini/cozunurlugu degistirir; 64 kanalli 512x512
baseline sonucuyla ayni deney degildir. Iki epoch sonuclari son model performansi
olarak yorumlanmamalidir. Her yeni deney icin yeni `--output` kullanin; kod onceki
modeli sessizce ezmez. Test skorunu gorup ayar secmeyin: ayarlari validation ile
secin, test'i final degerlendirme icin tutun. Dataset kontrollu bicimde
toplam test sinif dagilimiyla optimize edilmez.

## Dogrulama kapsami

Paketin egitim, checkpoint kaydi/yuklemesi, test raporu, grup ayrimi ve metrikleri
sentetik goruntu/maskelerle kontrol edildi. Sizin gercek dosyalariniz bu ortama
yuklenmedigi icin gercek veride egitim ve performans olcumu yapilmadi.
Rastgele baslatilan modelin basari duzeyi veri kalitesi, kisi dagilimi ve
anotasyonlara baglidir; burada bir Dice/IoU sonucu vaat edilmiyor.

Teknik kaynak: [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html).
