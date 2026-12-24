# FNN-GSO — Glider Snake Optimizer ile Bulanık-Sinir Ağı Entegrasyonu

Bu depo, **Hibrid Zeki Sistemler** yüksek lisans dersi (2026–2027 Güz) kapsamında **Glider Snake Optimizer (GSO)** ve varyantlarının (**GSODBO**, **LGSO**) TSK-1 Bulanık-Sinir Ağı (FNN) yapısına entegrasyonunu ve temel modellerle karşılaştırmasını içerir.

- **Başlangıç Deposu Atfı:** Bu çalışma, Prof. Dr. Uğur Yüzgeç tarafından ders kapsamında paylaşılan **Neuro-Fuzzy-Learning-Lab** başlangıç deposu temel alınarak geliştirilmiştir.
- **Öğrenci:** Kübra Uçar

## Eklenen ve Değiştirilen Bölümler

1. **`python/optimizers.py` (Güncellendi):**
   - Deponun `(objective, lower, upper, initial, opts)` arayüzüne uyumlu **`optimizer_gso`**, **`optimizer_gsodbo`** ve **`optimizer_lgso`** fonksiyonları yer alır (karşılaştırma hattında `GA` ve `PSO` ile birlikte).
   - Başlangıç popülasyonunda ilk birey olarak başlangıç FNN parametre vektörü (`initial`) korunur; tüm aday değerlendirmeleri ortak **`max_evals = 320` (FEs)** bütçesinden sayılır ve sınır kontrolü (`np.clip`) uygulanır.
2. **Birincil / Ortak Deney Hattı (`04_fnn_gso.py` ve `results_gso_all/`):**
   - `Ridge`, `kNN`, `MLP`, `ELM`, `RVFL`, `ANFIS`, `FNN-GSO`, `FNN-GSODBO`, `FNN-LGSO`, `FNN-GA` ve `FNN-PSO` modellerini ortak protokolde karşılaştırır.
   - Ortak 4 ek veri setinde (`airfoil.csv`, `yacht.csv`, `seeds.csv`, `sonar.csv`) sabit bölünme dosyaları (`*_split42.csv`) korunur; eski `energy_heating` / `wine` bölünmelerinin üzerine yazılmaz.
   - Çoklu seed (`mean ± std`) özetleri, yakınsama grafikleri ve karışıklık matrisleri `results_gso_all/` altında toplanır.
3. **Ek Veri Setleri Hattı (`python/05_fnn_gso_extra.py` ve `results_gso_extra/`):**
   - **Seoul Bike Sharing Demand** (Regresyon, UCI ID: 560, DOI: `10.24432/C5F62R`, **CC BY 4.0**) ve **Predict Students' Dropout and Academic Success** (Sınıflandırma, UCI ID: 697, **CC BY 4.0**) için otomatik ön işleme (`processed/`) ve kıyaslama hattı sağlar.
   - Sızıntısız yeni bölünme (`split_file=None`) ve **320 FEs** bütçesi kullanılır.
   - Çıktılar ana `3+3` / ortak sonuçlarla karışmaması için `results_gso_extra/` klasörüne yazılır: `extra_results_raw.csv`, `extra_results_mean_std.csv`, `convergence_*.png` ve `cm_*.png`.

## Veri Seti Katmanları ve Değerlendirme Metrikleri

| Katman | Veri Setleri | Bölünme | Çıktı Klasörü |
| :--- | :--- | :--- | :--- |
| Temel / Eski | `energy_heating`, `wine` (varsa) | Mevcut sabit bölünmeler | `results_gso_all/` |
| Ortak Ek (4'lü) | `airfoil`, `yacht`, `seeds`, `sonar` | Sabit `*_split42.csv` (~%60/%20/%20) | `results_gso_all/` |
| Yeni Ek (2'li) | `seoul_bike_extra`, `students_dropout_extra` | `split_file=None` (sızıntısız) | `results_gso_extra/` |

- **Regresyon metrikleri:** `MAE`, `RMSE`, `R²` ve eğitim süresi (`time_sec`).
- **Sınıflandırma metrikleri:** `Accuracy`, `macro Precision`, `macro Recall`, `macro F1`, karışıklık matrisi ve eğitim süresi (`time_sec`).

## Kurulum ve Çalıştırma

```bash
python -m venv .venv
# Windows
.venv\Scripts\python -m pip install -r python/requirements.txt
# Linux / Colab
pip install -r python/requirements.txt
