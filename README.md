# Duvar Takip Eden Robot: Yapay Sinir Ağı ile Yön Tahmini

24 ultrasonik sensör okumasından robotun dört hareketinden birini (ileri git, hafif sağa dön, keskin sağa dön, hafif sola dön) tahmin eden çok katmanlı algılayıcı (ÇKA). Eğitilen ağlar, Pygame ile yazılmış 2B simülasyonda robotu canlı olarak sürer.

> Aralık 2026'da, Konya Teknik Üniversitesi Bilgisayar Mühendisliği bölümünde Yapay Sinir Ağlarına Giriş dersi projesi olarak geliştirildi. Geliştiren: Yusuf Ziya Taşkın

![Simülasyon](results/figures/sim_app_oda.png)

**Teknolojiler:** Python, scikit-learn, NumPy, pandas, Streamlit, Pygame

## Sonuçlar

20 ağ, dört test senaryosunda denendi. Her senaryonun en iyi ağı:

| Senaryo | Ağ | Doğruluk |
|---|---|---|
| 5 katlı çapraz doğrulama | 24-48-4 | %93,71 |
| 10 katlı çapraz doğrulama | 24-96-48-4 | %93,84 |
| %80-%20 ayırma (5 tekrar) | 24-48-4 | %93,96 |
| Eğitim verisiyle test (ezber göstergesi) | 24-96-4 | %99,63 |

**Bu sayıların sınırı:** Veri saniyede 9 örnekle sırayla kaydedildiği için komşu örnekler birbirine çok benzer. Karıştırılmış doğrulamada bu benzer örnekler hem eğitime hem teste düşebilir. Veri karıştırılmadan zaman bloklarına ayrıldığında 24-48-4 ağının doğruluğu **%89,02**'ye iner.

| Aynı mimaride girdi | 10 katlı | 5 zaman bloğu |
|---|---|---|
| 2 özet mesafe | %98,86 | %98,90 |
| 4 özet mesafe | %98,83 | %98,52 |
| 24 ham sensör | %93,79 | %89,02 |

![Hata matrisi](results/figures/cm_cv10.png)

## Veri seti

[Wall-Following Robot Navigation Data](https://archive.ics.uci.edu/dataset/194/wall+following+robot+navigation+data), UCI Machine Learning Repository. Ananda Freire, Marcus Veloso, Guilherme Barreto. Lisans: CC BY 4.0. 5456 örnek, 4 sınıf. Dosyalar `data/` klasöründedir.

## Kurulum
Python **3.13** ile test edilmiştir (3.12 de olur; 3.11'de numpy 2.5.3 kurulamaz).
`requirements.txt` test edilen kesin sürümleri içerir. Aşağıdaki seçeneklerden **birini** uygulayın.
Tüm komutlar bu README'nin bulunduğu klasörde çalıştırılmalıdır.

### macOS
**A) Anaconda / Miniconda varsa**
```bash
cd <proje klasörü>
conda create -n ysa python=3.13 -y
conda activate ysa
pip install -r requirements.txt
```
**B) Anaconda yoksa** (Python 3.13: https://www.python.org/downloads/)
```bash
cd <proje klasörü>
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Sonraki açılışlarda yalnızca `conda activate ysa` (A) veya `source .venv/bin/activate` (B) yeterlidir.

### Windows
**A) Anaconda / Miniconda varsa** (Başlat menüsünden "Anaconda Prompt")
```bat
cd <proje klasörü>
conda create -n ysa python=3.13 -y
conda activate ysa
pip install -r requirements.txt
```
**B) Anaconda yoksa** (Python 3.13: https://www.python.org/downloads/, kurulumda
"Add python.exe to PATH" kutusunu işaretleyin; ardından Komut İstemi / cmd)
```bat
cd <proje klasörü>
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
PowerShell kullanılıyorsa etkinleştirme komutu `.venv\Scripts\Activate.ps1` şeklindedir; betik
çalıştırma engeli çıkarsa önce `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` çalıştırın.
Sonraki açılışlarda yalnızca `conda activate ysa` (A) veya `.venv\Scripts\activate` (B) yeterlidir.

### Kurulumu doğrulama (her iki sistemde)
```bash
python check_artifacts.py            # "SONUÇ: her şey tutarlı" yazmalı
python run_experiments.py --best     # ~25 sn, "Doğruluk: %93.96 ± 0.68 (raporda: %93.96)"
```
Not: Komutlar `python` ile çalıştırılır (ortam etkinken macOS'ta da `python` yeterlidir). Kayıtlı
simülasyon modelleri farklı bir scikit-learn sürümüyle uyuşmazsa ilk açılışta otomatik olarak
yeniden eğitilir (~15 sn).

## Çalıştırma
Ortam etkinken aşağıdaki komutlar macOS ve Windows'ta aynıdır.

| Komut | Ne yapar |
|---|---|
| `python run_experiments.py --best` | **Sunum:** %80-20 senaryosunun kazanan ağını (Ağ 6, 24-48-4) eğitir ve test eder (~25 sn) |
| `python run_experiments.py --best --senaryo train\|cv5\|cv10\|split80` | Seçilen senaryonun kazanan ağıyla aynı deney. Sonuç rapordaki değerle yan yana yazdırılır |
| `streamlit run app.py` | Arayüz: senaryo seç, "Bu senaryonun en iyi ağıyla eğit", ağ görünümü, robot demosu |
| `python sim_app.py` | Canlı simülasyon: 2 / 4 / 24 girdili ağlar (aynı mimari, 24-48-4 vb.) yan yana robot sürer |
| `python check_artifacts.py` | Kayıtlı sonuç ve modellerin güncel veri ve ayarlarla uyumunu denetler |
| `python run_experiments.py` | Rapordaki tüm deneyler: arama aşamaları + 4 senaryoda 20 ağ (~1 saat) |
| `python run_experiments.py --scenarios` | Sadece 4 senaryo × 20 ağ (~35 dk) |
| `python input_experiments.py` | Kontrollü girdi karşılaştırması (2/4/24-48-4) ve zamansal blok doğrulama (~4 dk) |
| `python sim_experiments.py` | Simülasyon deneyleri: haritalar, gürültü, sensör arızası, speküler yansıma (~12 dk) |
| `python run_experiments.py --quick` | Hızlı duman testi, `results_quick/` klasörüne yazar |

### Simülasyon kontrolleri
`1-4` harita · `R` aynı başlangıç ve aynı gürültüyle yeniden başlat · `SPACE` durdur · `N` gürültü ·
`F` rastgele sensör boz · `C` arızaları temizle · `T` arıza türü (yankı yok / takılı) ·
`S` speküler yansıma · `+/-` veya `↑/↓` hız · **sensör ışınına tıkla** → o sensörü üç robotta
birden boz/onar · `ESC` çıkış

## Girdi ve fiziksel sensör sayısı
| Model | Girdi | Kullandığı fiziksel sensörler |
|---|---|---|
| 2-48-4 | ön + sol özet mesafe | 8 (US11–US15, US18–US20) |
| 4-48-4 | ön/sol/sağ/arka özet mesafe | 15 (+ US5–US9, US23–US24) |
| 24-48-4 | 24 ham okuma | 24 |

Özet mesafe = yaydaki sensörlerin minimumu. Yaylar `sensor_readings_4.data` dosyasından birebir
doğrulandı. Not: `.names` metni "US1 önde" der, ancak veri ön yönün US13 (0°) olduğunu gösterir.

## Ağ hakkında
scikit-learn MLPClassifier: gizli katmanlarda sigmoid, mini-batch SGD + klasik momentum
(λ = `learning_rate_init`, α = `momentum`). Çıkış katmanı softmax, kayıp çapraz entropi, küçük L2
cezası (`alpha=1e-4`). Bu son üçü ders notlarındaki ÇKA'dan farklıdır.

## Dosyalar
- `ysa_core.py`: veri, ÇKA, tek katmanlı modeller, 4 senaryo
- `run_experiments.py`: arama aşamaları, 20 ağ × 4 senaryo, sunum modu (`--best`)
- `input_experiments.py`: girdi karşılaştırması ve zamansal blok doğrulama
- `sim_core.py`, `sim_models.py`, `sim_app.py`, `sim_experiments.py`: simülasyon
- `app.py`: Streamlit arayüzü · `ysa_plots.py`: grafikler · `check_artifacts.py`: tutarlılık denetimi
