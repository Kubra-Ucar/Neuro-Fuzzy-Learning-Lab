# Hibrid Zeki Sistemler — üç aşamalı ders kodu

**Başlangıç:** [Ortak kullanım kılavuzu](KULLANIM_KILAVUZU.md) ·
[Python kılavuzu](PYTHON_KULLANIM_KILAVUZU.md) ·
[GitHub'a yükleme](GITHUB_HAZIRLIK.md)

**Yeni Octave seçim ekranı:** `results = run_interactive();`
Adım adım kullanım: [Octave kullanım kılavuzu](OCTAVE_KULLANIM_KILAVUZU.md).
Veri tanıtımı, problem/model seçimi, açık kalan grafikler ve isteğe bağlı PNG + FIG kaydı içerir.

Bu paket, NN → FNN → FNN–GA/PSO sırasını regresyon ve sınıflandırmada gösterir.
Her iki ortamda aynı 3 regresyon + 3 sınıflandırma veri seti ve sabit bölünmeler vardır.
MATLAB/GNU Octave için `.m`, Python için `.py` dosyaları içerir.
Fuzzy Logic, Neural Network, Statistics veya Optimization Toolbox kullanılmaz.
Python modelleri NumPy ile açık olarak yazılmıştır; grafikler Matplotlib kullanır.

| Ders | Octave / MATLAB başlangıcı | Python başlangıcı | İçerik |
|---|---|---|---|
| 1 — NN | `nn.m` | `python/01_nn.py` | MLP, düzenlileştirilmiş ELM, RVFL; Mean, Ridge, kNN |
| 2 — FNN | `fnn.m` | `python/02_fnn.py` | Sabit TSK-1, adaptif TSK-0, ANFIS tarzı TSK-1, Fuzzy-RVFL öğretim varyantı |
| 3 — FNN–XX | `fnngapso.m` | `python/03_fnn_ga_pso.py` | Aynı TSK-1: gradyan hibrit eğitimi, GA ve PSO |

## Başlangıç

### GNU Octave veya MATLAB

Command Window içinde:

```matlab
% Current Folder: bu README'nin bulundugu proje klasoru
results = run_interactive(); % Veri tanıtımı, problem ve model seçimi
```

Üç dersi birlikte veya kısa denemeyi çalıştırmak için:

```matlab
run_all('classroom');  % Sabit ders ayarları
run_all('smoke');      % Az epoch / az değerlendirme, doğruluk karşılaştırması için değil
setup_course(); test_course();
```

Grafik altyapısı olmayan bir ortamda:

```matlab
setup_course();
cfg = course_config('classroom');
cfg.plots = false;
run_stage(1,cfg);
```

Kod, temel Octave/MATLAB işlemleriyle yazılmıştır. Yeni etkileşimli akış GNU Octave
11.3 üzerinde doğrulandı: iki problemde 24 model çalışması, PNG/FIG üretimi,
FIG yeniden açma ve kayıt kapalı çalışma. Otomatik grafik testleri gnuplot kullanır.
Python menüsü aynı akışı kullanır; MATLAB üzerinde yeni akış ayrıca doğrulanmadı.

### Python

Python 3.10 veya üzeri bir ortamda, terminalden:

```text
python -m venv .venv
.venv\Scripts\python -m pip install -r python/requirements.txt
.venv\Scripts\python python/run_interactive.py
```

Tek komut, kısa doğrulama ve test:

```text
.venv\Scripts\python python/run_course.py --stage 0 --profile classroom --no-plots
.venv\Scripts\python python/run_course.py --stage 0 --profile smoke --no-plots --no-save
.venv\Scripts\python -m unittest discover -s python -p "test_*.py" -v
```

`--no-plots` yalnızca sayısal çıktıları üretir.

## Altı ortak veri seti

| Örnek | Veri | Görev | Eğitim / doğrulama / test |
|---|---|---|---|
| `energy_heating` | Energy Efficiency, 768 satır, 8 ham girdi | Isıtma yükü tahmini | 460 / 153 / 155 |
| `wine` | Wine Recognition, 178 satır, 13 girdi | Üç üzüm çeşidinin sınıflandırılması | 105 / 34 / 39 |
| `airfoil` | Airfoil Self-Noise, 1503 satır, 5 girdi | Ses basıncı regresyonu | 901 / 300 / 302 |
| `yacht` | Yacht Hydrodynamics, 308 satır, 6 girdi | Direnç regresyonu | 184 / 61 / 63 |
| `seeds` | Seeds, 210 satır, 7 girdi | Üç buğday çeşidi | 126 / 42 / 42 |
| `sonar` | Sonar, 208 satır, 60 girdi | Kaya / metal silindir | 124 / 41 / 43 |

Ek verilerin dönüşümleri, lisansları ve kaynakları [data/EXTRA_DATASETS.md](data/EXTRA_DATASETS.md)
içindedir. Problem seçildikten sonra ilgili üç veriden biri seçilir.

Her iki veri Kaggle'da da bulunur. Paketteki dosyalar kaynak takibi için doğrudan
UCI'den alınmıştır; Kaggle hesabı, API anahtarı veya çalışma sırasında internet gerekmez.
Kaynaklar, lisanslar ve dosya doğrulama bilgileri `data/README.md` içindedir.

Enerjide yönelim ve cam dağılımı kategoriktir; yalnızca eğitimde görülen kategorilerden
one-hot kodlama yapılır. Böylece 8 ham girdi 16 sayısal girdiye dönüşür.
Diğer hedef olan soğutma yükü **girdi olarak kullanılmaz**. İstenirse ayrı bir
regresyon örneği için hedef sütunu MATLAB'da 10, Python'da 9 seçilebilir.

Wine örneği Wine Quality değildir; hedef üç çeşitten biridir. Etiketler one-hot
çıktılara çevrilir; her sınıf için bir çıktı skoru öğrenilir ve `argmax` sınıfı belirler.
Bu, **en küçük kareler tabanlı sınıflandırmadır**; softmax/cross-entropy eğitimi değildir.
Skorlar kalibre edilmiş olasılıklar olarak yorumlanmamalıdır.

## Derslerde öğrencinin göreceği fark

**MLP:** `tanh` gizli katmanın ağırlıkları ve çıktı ağırlıkları geri yayılım ve Adam ile öğrenilir.

**ELM:** Rastgele gizli ağırlıklar sabittir; çıktı ağırlıkları ridge en küçük karelerle bulunur.
Bu paket düzenlileştirilmiş bir ELM öğretim uygulamasıdır.

**RVFL:** ELM benzeri rastgele katmana ek olarak girdiden çıktıya doğrudan bağlantı vardır.
ELM ve RVFL her dil içinde aynı seed ile aynı rastgele gizli katmandan başlatılır.

**TSK / ANFIS:** Her kuralın her girdide Gauss üyeliği vardır. Çarpım t-normu ile
kural ateşleme gücü hesaplanır ve normalize edilir. Sıfırıncı derecede kural sonucu
sabittir; birinci derecede girdilerin doğrusal fonksiyonudur.

```text
mu_rj(x_j) = exp(-0.5 * ((x_j - c_rj) / sigma_rj)^2)
w_r       = product_j mu_rj(x_j)
alpha_r   = w_r / sum_s w_s
f_r(x)    = b_r                         [TSK-0]
f_r(x)    = b_r + sum_j a_rj * x_j       [TSK-1]
y_hat     = sum_r alpha_r * f_r(x)
```

Ürün ve normalizasyon log uzayında hesaplanır; çok küçük ateşleme güçlerinde sayısal
sıfıra düşme önlenir. Kural merkezleri araç kutusuz Lloyd kümeleme ile eğitim
girdilerinden başlatılır. Her kurala ait üyelikler bağımsızdır; tüm üyelik kombinasyonlarını
üreten bir ızgara kurulmaz. Kod **seyrek kural tabanlı ANFIS tarzı TSK ağıdır**;
MATLAB `anfis` fonksiyonunun birebir yeniden üretimi değildir.

`Fixed-TSK1`, başlangıç üyeliklerini sabit tutar. `Adaptive-TSK0` ve `ANFIS`,
çıktı katsayılarını ridge çözümüyle, öncül merkez/genişliklerini gradyan ve Adam ile
öğrenir; doğrulama hatasının en iyi olduğu epoch saklanır.

**Fuzzy-RVFL:** `[1, X, normalize kural ağırlıkları, rastgele tanh özellikleri]`
birleştirilir; çıktı ridge ile öğrenilir. Üyelikler sabittir. Bu açıkça adlandırılmış
bir **öğretim varyantıdır**, belirli bir Fuzzy-RVFL makalesinin birebir uygulaması
veya yeni araştırma katkısı olduğu iddia edilmez.

**FNN–GA/PSO:** Mimari ANFIS ile aynıdır. Arama vektörü yalnızca Gauss merkezlerini
ve `log(sigma)` değerlerini taşır. Her adayda çıktı katsayıları yalnızca eğitim
verisinden çözülür. Fitness, doğrulama RMSE'sidir; sınıflandırmada one-hot skor RMSE'sidir.
Test verisi fitness fonksiyonunun arayüzünde bulunmaz.

Enerji örneğinde 6 × 16 × 2 = **192**, Wine'da 6 × 13 × 2 = **156** öncül
parametresi aranır. Çıktı katsayıları bu vektöre eklenmez.

## Deneylerin ortak düzeni

- Aynı CSV bölünme dosyaları üç aşamada ve iki dilde kullanılır. Wine bölünmesi sınıf oranlarını gözetir.
- Ölçekleme ve kategorilerin öğrenilmesi yalnızca eğitim bölümünde yapılır.
- Regresyon ölçütleri orijinal hedef ölçeğinde RMSE, MAE ve R²'dir.
- Sınıflandırma ölçütleri accuracy, macro-F1, balanced accuracy ve karışıklık matrisidir.
- GA/PSO aynı popülasyon büyüklüğü ve **başlatma dahil 320 fitness çağrısı** kullanır.
- GA/PSO her dil içinde aynı ilk popülasyondan başlar; başlangıç FNN'si ilk adaydır.
- Merkezler eğitim aralığı ±0,5, standartlaştırılmış girdilerde sigma 0,15–3 ile sınırlanır.
- `repeated` profili aynı bölünmede 10 farklı model/optimizasyon seed'i çalıştırır. Bu çapraz doğrulama değildir.
- Python ve MATLAB RNG'leri farklıdır; aynı seed aynı rastgele ağırlıkları garanti etmez.
  İki dilin stokastik modellerinden birebir aynı skor beklenmez. Deterministik Ridge çıktıları ayrıca karşılaştırıldı.

## Çıktılar

MATLAB: `results/classroom/stage_1`, `stage_2`, `stage_3`.
Python menüsüz: `results_python/classroom/stage_0` (veya `stage_1/2/3`).
Python menülü: `results_python/session_TARIH_SAAT/`; PNG + SVG ve NPZ + JSON + CSV.

Octave etkileşimli girişinde kayıt seçilirse her çalıştırma için ayrı
`results/session_TARIH_SAAT/` klasörü oluşturulur. Veri tanıtımları `data_preview/`,
model ve ortak tahmin/F1 grafikleri ilgili `stage_0/1/2/3/` klasöründedir.
Sayısal tablo yalnızca Command Window'da gösterilir. Veri tanıtımı problem seçildikten
sonra yalnızca seçilen veri için açılır; tek modelde ortak karşılaştırma grafiği üretilmez.
Şekiller hem PNG hem Octave FIG olarak saklanır; kayıt seçilmezse dosya yazılmaz.

Her aşamada `metrics.csv` bulunur. MATLAB `.mat` dosyaları model, ölçekleyici,
veri bölünmesi, tahminler ve geçmişi saklar. Python `.npz` dosyaları tahmin ve
geçmişleri, `.json` dosyaları model katsayıları ve ön işlemi saklar. Kaydedilen Python
indeksleri sıfır, MATLAB indeksleri bir tabanlıdır.

Sınıflandırma satırlarında regresyon ölçütlerinin, regresyon satırlarında sınıflandırma
ölçütlerinin `NaN` olması beklenir. Aynı ayarlarla yeniden çalıştırmak ilgili sonuç
dosyalarını günceller; farklı deneyleri ayrı profile/klasör adıyla saklayın.

Önceki Octave ders ölçümleri `data/SIX_DATASETS_VALIDATION.md` içindedir.
Güncel test kapsamı `VALIDATION.md` dosyasındadır. Yerel deney sonuçları teslim paketine
dahil edilmez; komutlarla yeniden üretilebilir.

## Öğrencinin yeni veri ve sezgisel eklemesi

MATLAB'da `course_config.m` içindeki `cfg.examples` listesini; Python'da
`course_core.examples()` listesini yeni CSV, girdi ve hedef sütunlarıyla değiştirin.
Yeni veri için eski split dosyasını kullanmayın: MATLAB `split_file=''`,
Python `split_file=None` seçimi yeni, sınıflandırmada tabakalı bir bölünme oluşturur.
İki dil arasında karşılaştırılacaksa bu bölünmeyi bir kez CSV'ye kaydedip paylaşın.

CSV'nin tek başlık satırı, sayısal sütunları ve eksiksiz değerleri olmalıdır.
Metin kategorileri, eksik veriler, zaman serileri ve grup verileri için uygun ön işlem
ayrı tasarlanmalıdır; basit rastgele bölünme her veri seti için doğru değildir.

```matlab
setup_course();
cfg=course_config('classroom');
cfg.examples=cfg.examples(1);
cfg.examples(1).name='yeni_veri';
cfg.examples(1).csv_path=fullfile(pwd,'data','yeni_veri.csv');
cfg.examples(1).feature_columns=1:6;
cfg.examples(1).target_column=7;
cfg.examples(1).categorical_columns=[];
cfg.examples(1).split_file='';
run_student(@optimizer_xx_template,cfg);  % Önce bu şablonu uygulayın.
```

Python tarafında `student_example.py`, çalışan PSO bağlantısını gösterir.
`optimizers.py` içindeki `optimizer_xx_template` sözleşmesini uygulayıp
`run_student(optimizer_xx, cfg, datasets)` çağırın. Python sütunları sıfır tabanlıdır.
Her sezgisel aynı `objective, lower, upper, initial, opts` arayüzünü kullanır.

Ödev kapsamı ve makale beklentisi `ODEV_YONERGESI.md`, ders anlatım akışı
`DERS_AKISI.md` içindedir


## Öğrenci Katkısı: GSO, GSODBO ve LGSO Entegrasyonu
 
Bu çalışma, **Hibrid Zeki Sistemler** dersi kapsamında, Prof. Dr. Uğur Yüzgeç tarafından paylaşılan **Neuro-Fuzzy-Learning-Lab** başlangıç deposu temel alınarak **Kübra Uçar** tarafından geliştirilmiştir.
 
### Eklenen ve değiştirilen dosyalar
 
| Dosya | Durum | Yapılan iş |
|---|---|---|
| `python/optimizers.py` | Güncellendi | `optimizer_gso`, `optimizer_gsodbo`, `optimizer_lgso` eklendi |
| `python/04_fnn_gso.py` | Eklendi | Altı temel veri setinde 11 modelin karşılaştırması |
| `python/05_fnn_gso_extradataset.py` | Eklendi | İki ek verinin ön işlemesi ve sekiz veri setinde karşılaştırma |
| `data/SeoulBikeData.csv`, `data/academicsuccess.csv` | Eklendi | Ek ham veriler |
| `python/requirements.txt` | Güncellendi | `pandas` bağımlılığı eklendi |
| `README.md` | Güncellendi | Bu bölüm |
 
`python/course_core.py` üzerinde yukarıdaki güncellemeler sırasında değişiklik yapılmadı.
 
#### Optimizer'lar
 
Hepsi ortak `objective, lower, upper, initial, opts` arayüzünü, 16 bireyi ve başlatma dahil **320 fitness çağrısını** kullanır.
 
- **`FNN-GSO`:** `xbest` ve `prev_snake` kılavuzlu, sinüzoidal süzülme ve lider çevresinde sömürü hareketleri. **Glider Snake Optimizer'dan esinlenen basitleştirilmiş bir varyanttır; yayımlanmış algoritmanın (El-kenawy ve ark., 2026) birebir uygulaması değildir.** Adım katsayısı ve hareket denklemleri farklıdır, açgözlü seçim kullanır, zayıf birey değiştirme aşaması yoktur.
- **`FNN-GSODBO`:** Dung Beetle Optimizer'dan alınan üç mekanizma: en kötü çözümden uzaklaşma terimi, `xbest` etrafında daralan sömürü sınırları ve son 4 bireye (16'da 4, %25) uygulanan hırsız araması.
- **`FNN-LGSO`:** Süzülme hareketine Mantegna yöntemiyle üretilen (beta = 1,5) Lévy adımı ekler.
 
#### Sonradan yapılan düzeltmeler
 
- **Çoklu seed:** `Config()` yalnızca seed 11 içerdiği için `run_multi_seed=True` tek deney çalıştırıyordu. `04` ve `05` artık `Config.for_profile("repeated")` ile seed 11–20 kullanır.
- **`05` kapsamı:** Yalnızca iki ek veri çalışıyordu; artık sekiz veri setinin tamamı tek çalıştırmada işlenir.
- **pandas 3 uyumu:** `05` içindeki metin sütunu kontrolü `is_numeric_dtype` ile yapılır.
- **kNN belleği:** Uzaklıklar 256'lık bloklarla hesaplanır.
- **GSODBO:** `xworst = pop[-1].copy()` ile görünüm yerine bağımsız kopya kullanılır (sonuçları değiştirmez).
- **Açıklamalar:** `04`, `05` ve `optimizers.py` içindeki bazı açıklamalar güncellendi; `05` yorumları İngilizceye çevrildi.
 
### Deney düzeni
 
| Veri seti | Görev | Örnek / ham girdi | Bölme |
|---|---|---|---|
| Energy (heating) | Regresyon | 768 / 8 (one-hot sonrası 16) | Kayıtlı, sabit |
| Airfoil | Regresyon | 1503 / 5 | Kayıtlı, sabit |
| Yacht | Regresyon | 308 / 6 | Kayıtlı, sabit |
| Wine | Sınıflandırma (3) | 178 / 13 | Kayıtlı, sabit |
| Seeds | Sınıflandırma (3) | 210 / 7 | Kayıtlı, sabit |
| Sonar | Sınıflandırma (2) | 208 / 60 | Kayıtlı, sabit |
| Seoul Bike | Regresyon | ilk 2000 satır / 14 | Her seed'de yeni 60/20/20 |
| Students Dropout | Sınıflandırma (3) | 4424 / 36 | Her seed'de yeni 60/20/20, tabakalı |
 
Modeller: Ridge, kNN, MLP, ELM, RVFL, ANFIS, FNN-GSO, FNN-GSODBO, FNN-LGSO, FNN-GA, FNN-PSO. FNN modellerinde 6 kurallı TSK-1 kullanılır. Ölçekleme yalnızca eğitim verisinden öğrenilir; fitness doğrulama RMSE'sidir ve test verisi model seçiminde kullanılmaz.
 
#### Eklenen veri setleri: kaynak, atıf ve lisans
 
Her iki veri seti UCI Machine Learning Repository'den alınmıştır ve [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) lisansı ile dağıtılır. Bu lisans uygun atıf yapılmasını ve yapılan değişikliklerin belirtilmesini ister; proje koduna uygulanmaz.
 
**Seoul Bike Sharing Demand** (`data/SeoulBikeData.csv`)
 
- Atıf: Seoul Bike Sharing Demand [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5F62R
- Kaynak: https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand
- Lisans: CC BY 4.0
- Bu çalışmadaki işlem: tarih sütunundan ay ve haftanın günü türetilip tarih çıkarılmış, kategorik sütunlar tamsayı koduna çevrilmiş ve yalnızca ilk 2000 satır kullanılmıştır.
 
**Predict Students' Dropout and Academic Success** (`data/academicsuccess.csv`)
 
- Atıf: Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). Predict Students' Dropout and Academic Success [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89
- Kaynak: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
- Lisans: CC BY 4.0
- Bu çalışmadaki işlem: metin sütunları (sınıf etiketi dahil) sayısal koda çevrilmiştir.
 
### Kurulum
 
Komutlar deponun ana klasöründen çalıştırılır (Python 3.10 veya üzeri).
 
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
 
pip install -r python/requirements.txt
```
 
### Hangi kod hangi sonucu üretir
 
| Komut | Kapsam | Çıktı klasörü |
|---|---|---|
| `python python/05_fnn_gso_extradataset.py` | **8 veri seti, 10 seed (aşağıdaki tüm tablolar)** | `results_gso_extra/` |
| `python python/04_fnn_gso.py` | Yalnızca 6 temel veri seti, 10 seed | `results_gso_all/` |
 
Aşağıdaki sonuçlar için yalnızca `05` yeterlidir. `05`, metrik fonksiyonlarını `04` dosyasından yüklediği için iki dosya da aynı klasörde bulunmalıdır. İki çekirdekli, GPU'suz bir makinede `05` yaklaşık yarım saat sürer. Tek seed'lik hızlı deneme için dosyanın son satırında `run_multi_seed=False` yapın.
 
| `05` çıktısı | `04` çıktısı | İçerik |
|---|---|---|
| `extra_results_raw.csv` | `summary_results_raw.csv` | Her veri, model ve seed için ayrı satır |
| `extra_results_mean_std.csv` | `summary_results_mean_std.csv` | Ortalama ve standart sapma |
| `convergence_*_seed11.png` | aynı adlar | Sezgisel modellerin yakınsama eğrileri |
| `cm_fnn_*_seed11.png` | aynı adlar | GSO ailesinin karışıklık matrisleri |
| `processed/` | yok | Sayısala çevrilmiş ek veriler |
 
Aynı komut yeniden çalıştırıldığında dosyaların üzerine yazılır.
 
### Beklenen sonuçlar (10 seed, ortalama ± standart sapma)
 
**Test RMSE (düşük olan iyi)**
 
| Model | Energy | Airfoil | Yacht | Seoul |
|---|---:|---:|---:|---:|
| Ridge | 2.73 ± 0.00 | 4.85 ± 0.00 | 10.06 ± 0.00 | 112.51 ± 8.45 |
| kNN | 3.54 ± 0.00 | 3.24 ± 0.00 | 11.01 ± 0.00 | 104.99 ± 8.31 |
| MLP | 2.62 ± 0.18 | 3.62 ± 0.14 | 4.23 ± 0.41 | 94.48 ± 9.29 |
| ELM | 3.40 ± 0.16 | 4.11 ± 0.13 | 9.29 ± 1.16 | 111.27 ± 8.61 |
| RVFL | 2.74 ± 0.04 | 4.00 ± 0.15 | 8.83 ± 1.41 | 110.94 ± 7.07 |
| ANFIS | 0.75 ± 0.37 | 2.57 ± 0.12 | 1.13 ± 0.43 | 80.47 ± 10.71 |
| FNN-GSO | 2.18 ± 0.73 | 3.66 ± 0.22 | 3.26 ± 2.92 | 101.58 ± 7.51 |
| FNN-GSODBO | 1.82 ± 0.34 | 3.29 ± 0.30 | 2.25 ± 0.84 | 95.04 ± 3.71 |
| FNN-LGSO | 2.09 ± 0.21 | 3.48 ± 0.21 | 3.28 ± 1.40 | 101.05 ± 11.10 |
| FNN-GA | 1.71 ± 0.40 | 3.65 ± 0.22 | 3.04 ± 0.82 | 102.69 ± 9.38 |
| FNN-PSO | 1.49 ± 0.23 | 3.28 ± 0.25 | 1.86 ± 0.47 | 96.67 ± 7.92 |
 
**Test MAE (düşük olan iyi)**
 
| Model | Energy | Airfoil | Yacht | Seoul |
|---|---:|---:|---:|---:|
| Ridge | 1.88 ± 0.00 | 3.75 ± 0.00 | 8.34 ± 0.00 | 77.67 ± 4.26 |
| kNN | 2.60 ± 0.00 | 2.43 ± 0.00 | 6.10 ± 0.00 | 68.32 ± 4.58 |
| MLP | 1.81 ± 0.09 | 2.71 ± 0.08 | 2.83 ± 0.26 | 64.74 ± 4.39 |
| ELM | 2.58 ± 0.17 | 3.10 ± 0.08 | 6.84 ± 0.68 | 77.48 ± 3.98 |
| RVFL | 1.88 ± 0.05 | 3.02 ± 0.12 | 6.39 ± 1.08 | 76.62 ± 3.16 |
| ANFIS | 0.50 ± 0.22 | 1.98 ± 0.10 | 0.73 ± 0.22 | 54.20 ± 7.63 |
| FNN-GSO | 1.41 ± 0.22 | 2.75 ± 0.11 | 1.93 ± 0.79 | 70.73 ± 4.65 |
| FNN-GSODBO | 1.25 ± 0.18 | 2.50 ± 0.22 | 1.58 ± 0.47 | 66.20 ± 3.00 |
| FNN-LGSO | 1.42 ± 0.12 | 2.69 ± 0.15 | 2.23 ± 0.73 | 69.96 ± 6.10 |
| FNN-GA | 1.22 ± 0.25 | 2.76 ± 0.16 | 1.87 ± 0.37 | 71.32 ± 5.36 |
| FNN-PSO | 1.07 ± 0.16 | 2.54 ± 0.17 | 1.31 ± 0.34 | 67.93 ± 5.59 |
 
**Test R² (yüksek olan iyi)**
 
| Model | Energy | Airfoil | Yacht | Seoul |
|---|---:|---:|---:|---:|
| Ridge | 0.930 ± 0.000 | 0.477 ± 0.000 | 0.564 ± 0.000 | 0.371 ± 0.056 |
| kNN | 0.882 ± 0.000 | 0.766 ± 0.000 | 0.477 ± 0.000 | 0.452 ± 0.060 |
| MLP | 0.935 ± 0.009 | 0.708 ± 0.022 | 0.922 ± 0.016 | 0.557 ± 0.050 |
| ELM | 0.891 ± 0.010 | 0.623 ± 0.023 | 0.622 ± 0.091 | 0.385 ± 0.058 |
| RVFL | 0.929 ± 0.002 | 0.643 ± 0.027 | 0.656 ± 0.104 | 0.387 ± 0.058 |
| ANFIS | 0.994 ± 0.007 | 0.853 ± 0.014 | 0.994 ± 0.005 | 0.672 ± 0.081 |
| FNN-GSO | 0.951 ± 0.039 | 0.701 ± 0.037 | 0.921 ± 0.170 | 0.486 ± 0.060 |
| FNN-GSODBO | 0.968 ± 0.013 | 0.758 ± 0.045 | 0.975 ± 0.022 | 0.549 ± 0.050 |
| FNN-LGSO | 0.959 ± 0.008 | 0.730 ± 0.032 | 0.946 ± 0.052 | 0.491 ± 0.085 |
| FNN-GA | 0.971 ± 0.012 | 0.703 ± 0.036 | 0.957 ± 0.021 | 0.474 ± 0.071 |
| FNN-PSO | 0.979 ± 0.006 | 0.759 ± 0.038 | 0.984 ± 0.008 | 0.534 ± 0.062 |
 
**Test Accuracy, % (yüksek olan iyi)**
 
| Model | Wine | Seeds | Sonar | Dropout |
|---|---:|---:|---:|---:|
| Ridge | 100.0 ± 0.0 | 92.9 ± 0.0 | 74.4 ± 0.0 | 75.3 ± 1.0 |
| kNN | 100.0 ± 0.0 | 92.9 ± 0.0 | 81.4 ± 0.0 | 70.1 ± 1.0 |
| MLP | 100.0 ± 0.0 | 95.2 ± 0.0 | 73.7 ± 3.1 | 76.1 ± 1.0 |
| ELM | 97.4 ± 3.0 | 93.6 ± 1.2 | 73.5 ± 4.7 | 71.1 ± 1.5 |
| RVFL | 97.2 ± 5.6 | 93.3 ± 1.5 | 68.8 ± 7.3 | 75.3 ± 0.9 |
| ANFIS | 99.5 ± 1.1 | 93.6 ± 1.2 | 77.7 ± 5.7 | 75.3 ± 1.1 |
| FNN-GSO | 97.7 ± 2.5 | 95.0 ± 2.9 | 74.2 ± 6.5 | 75.1 ± 0.8 |
| FNN-GSODBO | 97.2 ± 3.9 | 95.5 ± 1.8 | 74.7 ± 4.0 | 75.6 ± 1.0 |
| FNN-LGSO | 98.2 ± 2.7 | 95.0 ± 1.8 | 75.1 ± 5.5 | 75.2 ± 1.2 |
| FNN-GA | 96.2 ± 4.1 | 93.3 ± 2.5 | 75.3 ± 3.7 | 74.9 ± 0.7 |
| FNN-PSO | 97.4 ± 3.0 | 94.3 ± 1.2 | 76.7 ± 4.2 | 75.2 ± 1.1 |
 
**Test Macro-F1, % (yüksek olan iyi)**
 
| Model | Wine | Seeds | Sonar | Dropout |
|---|---:|---:|---:|---:|
| Ridge | 100.0 ± 0.0 | 92.8 ± 0.0 | 74.4 ± 0.0 | 61.3 ± 1.7 |
| kNN | 100.0 ± 0.0 | 92.8 ± 0.0 | 80.9 ± 0.0 | 59.1 ± 1.5 |
| MLP | 100.0 ± 0.0 | 95.2 ± 0.0 | 73.4 ± 3.2 | 65.7 ± 1.9 |
| ELM | 97.5 ± 2.9 | 93.5 ± 1.2 | 73.1 ± 4.8 | 55.2 ± 2.6 |
| RVFL | 97.4 ± 5.2 | 93.3 ± 1.5 | 68.6 ± 7.5 | 62.6 ± 1.7 |
| ANFIS | 99.5 ± 1.1 | 93.5 ± 1.2 | 77.5 ± 5.8 | 65.9 ± 1.3 |
| FNN-GSO | 97.8 ± 2.4 | 95.0 ± 2.9 | 74.0 ± 6.6 | 62.3 ± 1.9 |
| FNN-GSODBO | 97.3 ± 3.7 | 95.5 ± 1.8 | 74.3 ± 4.3 | 63.5 ± 1.7 |
| FNN-LGSO | 98.2 ± 2.7 | 95.0 ± 1.8 | 74.9 ± 5.8 | 62.4 ± 2.0 |
| FNN-GA | 96.2 ± 4.0 | 93.3 ± 2.5 | 75.2 ± 3.6 | 62.7 ± 1.5 |
| FNN-PSO | 97.4 ± 2.9 | 94.3 ± 1.2 | 76.4 ± 4.5 | 63.0 ± 2.7 |
 
Macro Precision ve macro Recall değerleri CSV dosyalarındadır.
 
**8 veri setinde ortalama sıra** (regresyonda RMSE, sınıflandırmada accuracy)
 
| Model | Ortalama sıra |
|---|---:|
| ANFIS | 2.56 |
| FNN-GSODBO | 4.06 |
| FNN-PSO | 4.19 |
| MLP | 4.50 |
| FNN-LGSO | 5.06 |
| FNN-GSO | 6.31 |
| FNN-GA | 6.69 |
| kNN | 7.06 |
| Ridge | 8.06 |
| RVFL | 8.38 |
| ELM | 9.13 |
 
Gradyanla eğitilen ANFIS genel sıralamada birincidir. GSO ailesinde en iyisi FNN-GSODBO'dur; beş sezgisel model arasındaki farklar istatistiksel olarak anlamlı bulunmamıştır.
 
### Tekrarlanabilirlik notları
 
- Tablolardaki değerler 10 seed’lik tek bir çalıştırmanın (CPU) çıktısıdır. Farklı sürüm veya donanımda, özellikle sınıflandırma sonuçlarında küçük farklar görülebilir; süreler makineye bağlıdır.
- Altı temel veride standart sapma yalnızca model ve optimizasyon rastgeleliğini, iki ek veride ayrıca bölme farkını yansıtır.
- Seoul'un ilk 2000 satırı yalnızca kış dönemini (Aralık 2017 – Şubat 2018) kapsar. Tüm veri için `seoul_max_rows=None` kullanılabilir; sonuçlar değişir.
- Ek verilerdeki kategorik sütunlar one-hot yerine tamsayı koduyla verilir.
- Ortalama sıra tablosu, istatistik testleri ve bildirideki şekiller bu iki script tarafından üretilmez; sıra ve testler ortalama sonuçlardan ayrıca hesaplanmıştır.
