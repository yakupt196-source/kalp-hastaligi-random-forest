# 4 Haftalık İş Planı

Her haftanın görevleri GitHub **Issues** olarak da açılabilir. Tamamlanan maddeler işaretlenir (`[x]`).

---

## Hafta 1 — Kurulum ve Keşifsel Veri Analizi (EDA)

- [x] GitHub reposunun oluşturulması ve klasör yapısı
- [x] README, `.gitignore`, `requirements.txt`
- [ ] Sanal ortam (venv) kurulumu ve paketlerin yüklenmesi
- [ ] Veri setinin Kaggle'dan indirilip `data/raw/heart.csv` olarak eklenmesi
- [ ] `notebooks/01_eda.ipynb`:
  - [ ] Verinin boyutu, sütun tipleri, ilk satırlar (`shape`, `info`, `head`)
  - [ ] Eksik değer ve tekrar eden satır kontrolü
  - [ ] Hedef değişkenin dağılımı (sınıf dengesi)
  - [ ] Sayısal değişkenlerin histogramları ve kutu grafikleri (aykırı değerler)
  - [ ] Kategorik değişkenlerin hastalık durumuna göre dağılımı
  - [ ] Korelasyon ısı haritası
  - [ ] Hatalı değerlerin tespiti (ör. `Cholesterol = 0`, `RestingBP = 0`)
- [ ] Grafiklerin `reports/figures/` klasörüne kaydedilmesi
- [ ] EDA bulgularının README'ye kısa özet olarak eklenmesi

## Hafta 2 — Ön İşleme ve İlk Modeller

- [ ] Hatalı / sıfır değerlerin ele alınması (medyan ile doldurma vb.)
- [ ] Kategorik değişkenlerin one-hot encoding ile dönüştürülmesi
- [ ] Eğitim / test ayrımı (%80 / %20, `stratify` ile)
- [x] `src/preprocess.py` dosyasının yazılması
- [x] Temel modeller: Lojistik Regresyon ve tek Karar Ağacı (`src/train.py`)
- [x] İlk Rassal Orman modeli (`src/train.py`)
- [ ] Gerçek veriyle eğitimin çalıştırılması ve sonuçların README'ye işlenmesi
- [ ] Modellerin ilk karşılaştırması

## Hafta 3 — İyileştirme ve Değerlendirme

- [ ] `GridSearchCV` + 5 katlı çapraz doğrulama ile hiperparametre ayarı
  (`n_estimators`, `max_depth`, `max_features`, `min_samples_leaf`)
- [ ] Metrikler: accuracy, precision, **recall**, F1, ROC-AUC
- [ ] Karmaşıklık matrisi ve ROC eğrisi
- [ ] Özellik önem (feature importance) grafiği
- [ ] Ağaç sayısı – doğruluk ilişkisi grafiği
- [ ] En iyi modelin `models/` klasörüne kaydedilmesi (`joblib`)
- [ ] README'deki sonuç tablosunun doldurulması

## Hafta 4 — Uygulama ve Teslim

- [ ] `app/app.py`: Streamlit ile tahmin arayüzü
- [ ] README'nin son hali (sonuçlar, grafikler, ekran görüntüsü)
- [ ] Kod temizliği ve yorum satırları
- [ ] Sunum hazırlığı
