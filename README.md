# Kalp Hastalığı Tahmini — Rassal Orman (Random Forest)

Bu projede hastaların klinik verilerinden **kalp hastalığı olup olmadığını** tahmin eden bir
**Rassal Orman Sınıflandırma (Random Forest Classification)** modeli geliştirilmektedir.
Proje 4 hafta sürecek ve ilerleme her hafta bu README'de güncellenecektir.

> ⚠️ Bu proje eğitim amaçlıdır. Model bir **teşhis aracı değildir**, tıbbi karar için kullanılamaz.

---

## 🎯 Amaç

- Kalp hastalığı riskini etkileyen faktörleri veri analiziyle ortaya çıkarmak
- Rassal Orman modelini eğitmek ve tek bir Karar Ağacı / Lojistik Regresyon ile karşılaştırmak
- Sağlık alanına uygun metriklerle (özellikle **recall**) modeli değerlendirmek
- Sonucu basit bir **Streamlit** arayüzü ile kullanılabilir hale getirmek

## 🌲 Rassal Orman Nedir?

Rassal Orman, çok sayıda karar ağacının birlikte karar verdiği bir topluluk (ensemble) yöntemidir:

1. **Bootstrap (Bagging):** Her ağaç, veri setinden rastgele (tekrarlı) seçilmiş farklı bir örnekle eğitilir.
2. **Rastgele özellik seçimi:** Her bölünmede tüm sütunlar yerine rastgele bir alt küme denenir.
3. **Çoğunluk oyu:** Sınıflandırmada sonucu ağaçların çoğunluğunun verdiği karar belirler.

Böylece tek bir ağacın ezberleme (overfitting) eğilimi azalır, model daha kararlı hale gelir.

## 📊 Veri Seti

**Heart Failure Prediction Dataset** — Kaggle (fedesoriano)
🔗 https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction

- 918 hasta, 11 özellik + 1 hedef değişken
- Dosya `data/raw/heart.csv` konumuna konulmalıdır

| Sütun | Açıklama |
|---|---|
| `Age` | Yaş |
| `Sex` | Cinsiyet (M / F) |
| `ChestPainType` | Göğüs ağrısı tipi (TA, ATA, NAP, ASY) |
| `RestingBP` | Dinlenme kan basıncı (mm Hg) |
| `Cholesterol` | Serum kolesterol (mg/dl) |
| `FastingBS` | Açlık kan şekeri > 120 mg/dl (1 / 0) |
| `RestingECG` | Dinlenme EKG sonucu (Normal, ST, LVH) |
| `MaxHR` | Ulaşılan maksimum kalp atış hızı |
| `ExerciseAngina` | Egzersizle oluşan anjina (Y / N) |
| `Oldpeak` | ST depresyonu |
| `ST_Slope` | ST segment eğimi (Up, Flat, Down) |
| **`HeartDisease`** | **Hedef:** 1 = kalp hastalığı var, 0 = yok |

## 📁 Proje Yapısı

```
kalp-hastaligi-random-forest/
├── data/
│   ├── raw/              # Ham veri (heart.csv) — değiştirilmez
│   └── processed/        # Temizlenmiş veri
├── notebooks/
│   ├── 01_eda.ipynb             # Keşifsel veri analizi
│   ├── 02_preprocessing.ipynb   # Ön işleme
│   └── 03_modeling.ipynb        # Model eğitimi ve değerlendirme
├── src/
│   ├── preprocess.py     # Veri temizleme ve dönüştürme
│   ├── train.py          # Model eğitimi
│   └── evaluate.py       # Metrikler ve grafikler
├── models/               # Kaydedilmiş model (.pkl)
├── reports/figures/      # Grafikler
├── app/app.py            # Streamlit arayüzü
├── docs/PLAN.md          # 4 haftalık iş planı
├── requirements.txt
└── README.md
```

## ⚙️ Kurulum

```bash
git clone https://github.com/yakupt196-source/kalp-hastaligi-random-forest.git
cd kalp-hastaligi-random-forest
python -m venv venv
# Windows: venv\Scripts\activate   |   Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

## 🚀 Modeli Eğitme

`data/raw/heart.csv` yerindeyken proje ana klasöründe:

```bash
python src/train.py          # Lojistik Regresyon, Karar Ağacı ve Rassal Orman'ı eğitir
python src/train.py --tune   # + GridSearchCV ile Rassal Orman hiperparametre ayarı
```

Çıktılar:
- `reports/sonuclar.csv` → modellerin test sonuçları
- `reports/figures/` → karmaşıklık matrisi, ROC eğrileri, özellik önemi, ağaç sayısı–doğruluk grafiği
- `models/rassal_orman.pkl` → kaydedilmiş model

## 📅 Haftalık İlerleme

| Hafta | Konu | Durum |
|---|---|---|
| 1 | Repo kurulumu, veri seti, keşifsel veri analizi (EDA) | 🟡 Devam ediyor |
| 2 | Ön işleme, temel modeller, ilk Rassal Orman | ⚪ Bekliyor |
| 3 | Hiperparametre ayarı, değerlendirme, özellik önemi | ⚪ Bekliyor |
| 4 | Streamlit arayüzü, raporlama, sunum | ⚪ Bekliyor |

Ayrıntılı görev listesi: [docs/PLAN.md](docs/PLAN.md)

## 📈 Sonuçlar

_3. haftada doldurulacak._

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Lojistik Regresyon | – | – | – | – | – |
| Karar Ağacı | – | – | – | – | – |
| **Rassal Orman** | – | – | – | – | – |

## 🛠️ Kullanılan Teknolojiler

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Streamlit · Jupyter
