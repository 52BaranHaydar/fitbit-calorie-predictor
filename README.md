# 🔥 FitPulse AI - Fitbit Günlük Aktivite & Kalori Analitik Platformu

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.2%2B-F7931E.svg)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive-3F4F75.svg)](https://plotly.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**FitPulse AI**, Fitbit akıllı saat kullanıcılarının günlük fiziksel aktivite verilerini (Adım sayısı, aktif dakikalar, mesafe, hareketsiz süreler) işleyerek **Yapay Zeka ve Makine Öğrenimi (ML)** modelleri ile günlük yakılan kalori miktarını yüksek doğrulukla tahmin eden etkileşimli bir web uygulaması ve veri analitiği platformudur.

---

## 📱 Uygulama Ekran Görüntüleri (Application Screenshots)

### 🏠 1. Genel Bakış & Metrik Paneli
![Genel Bakış Dashboard](assets/main_dashboard.png)

---

### 🔥 2. Yapay Zeka Canlı Kalori Tahmin Motoru & Akıllı Spor Tavsiyeleri
![Canlı Tahmin Motoru](assets/predict_dashboard.png)

---

### 📊 3. Etkileşimli Keşifsel Veri Analizi (EDA & Korelasyon Matrisi)
![Etkileşimli EDA](assets/eda_dashboard.png)

---

### 🤖 4. Model Karşılaştırma & Değişken Önem Sıralaması
![Model Benchmark & Özellik Önem Sıralaması](assets/benchmark_dashboard.png)

---

## 🌟 Öne Çıkan Özellikler

- **🏠 Genel Bakış & Metrik Kartları**: Tekil kullanıcı sayısı, ortalama adım, ortalama kalori ve dinamik veri filtreleme.
- **📊 Etkileşimli Keşifsel Veri Analizi (EDA)**: Plotly tabanlı ısı haritaları (Heatmap), korelasyon matrisi, adım-kalori saçılım grafikleri ve zaman serisi analizleri.
- **🔥 Canlı Yapay Zeka Kalori Tahmin Motoru**: Kullanıcının girdiği fiziksel aktivite değerlerine göre anında kalori tahmini ve kişiselleştirilmiş aktivite tavsiye motoru.
- **🤖 Model Karşılaştırma Dashboard'u**: Linear Regression, Ridge, Lasso, Random Forest, Gradient Boosting ve HistGradientBoosting modellerinin **R², MAE, RMSE, MAPE** kıyaslamaları ve değişken önem sıralamaları.
- **📁 Toplu CSV Tahmin Motoru**: Fitbit / Akıllı saat CSV verilerini yükleyerek toplu tahmin alma ve sonuçları `.csv` formatında indirme imkanı.

---

## 🛠️ Kullanılan Teknolojiler & Kütüphaneler

- **Web Framework**: [Streamlit](https://streamlit.io/)
- **Makine Öğrenimi & Veri İşleme**: Scikit-Learn, Pandas, NumPy, Joblib
- **Görselleştirme**: Plotly Express & Graph Objects, Seaborn, Matplotlib
- **Gelişmiş Algoritmalar**: HistGradientBoostingRegressor, Random Forest, Gradient Boosting

---

## 📊 Model Başarım Tablosu (Benchmark Results)

| Model | MAE (kcal) | RMSE (kcal) | R² (Açıklayıcılık) | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: |
| 🏆 **Hist Gradient Boosting** | **382.98** | **507.17** | **0.4756** | **14.12%** |
| 🥇 **Gradient Boosting** | 385.78 | 510.94 | 0.4677 | 13.38% |
| 🥈 **Linear Regression** | 404.16 | 528.93 | 0.4296 | 15.87% |
| 🥉 **Lasso** | 404.63 | 529.31 | 0.4288 | 15.88% |
| **Ridge** | 410.11 | 534.10 | 0.4184 | 16.04% |
| **Extra Trees** | 402.29 | 536.53 | 0.4131 | 14.10% |
| **Random Forest** | 423.69 | 556.31 | 0.3690 | 14.91% |

> **Not:** Modeller, kullanıcı düzeyindeki veri sızıntısını önlemek için `GroupShuffleSplit` (User ID bazlı ayrım) ile doğrulanmıştır.

---

## 💻 Yerel Kurulum ve Çalıştırma

### 1. Repoyu Klonlayın
```bash
git clone https://github.com/52BaranHaydar/fitbit-calorie-predictor.git
cd fitbit-calorie-predictor
```

### 2. Sanal Ortam Oluşturun (Opsiyonel ama Önerilir)
```bash
python3 -m venv venv
source venv/bin/activate  # macOS / Linux
# venv\Scripts\activate   # Windows
```

### 3. Bağımlılıkları Yükleyin
```bash
pip install -r requirements.txt
```

### 4. Modeli Eğitin (Opsiyonel - `model_pipeline.pkl` oluşturur)
```bash
python3 train_model.py
```

### 5. Streamlit Uygulamasını Başlatın
```bash
streamlit run app.py
```
Uygulama tarayıcınızda otomatik olarak `http://localhost:8501` adresinde açılacaktır.

---

## 🚀 GitHub ve Streamlit Cloud Deployment (Yaygınlaştırma)

Bu projeyi **GitHub** hesabınıza (`52BaranHaydar`) yükleyip **Streamlit Community Cloud** üzerinde ücretsiz olarak canlıya almak için şu adımları izleyin:

### 1. GitHub Reposu Oluşturun ve Yükleyin
```bash
git init
git add .
git commit -m "feat: Initial commit for FitPulse AI Streamlit App with Screenshots"
git branch -M main
git remote add origin https://github.com/52BaranHaydar/fitbit-calorie-predictor.git
git push -u origin main
```

### 2. Streamlit Cloud Üzerinde Yayına Alın
1. [share.streamlit.io](https://share.streamlit.io/) adresine gidin ve GitHub hesabınızla (`52BaranHaydar`) giriş yapın.
2. **"New app"** butonuna tıklayın.
3. GitHub deponuzu (`52BaranHaydar/fitbit-calorie-predictor`), `main` dalını ve ana dosya olarak `app.py`'ı seçin.
4. **"Deploy!"** butonuna tıklayın. Uygulamanız birkaç saniye içinde canlıya geçecektir!

---

## 📁 Proje Dosya Yapısı

```text
├── assets/                     # README ve dokümantasyon ekran görüntüleri
│   ├── main_dashboard.png
│   ├── predict_dashboard.png
│   ├── eda_dashboard.png
│   └── benchmark_dashboard.png
├── Daily_activity_clean.csv    # Temizlenmiş Fitbit aktivite veri seti
├── calisma2_improved.ipynb     # Yenilenmiş & Türkçe Açıklamalı Jupyter Notebook
├── train_model.py              # Özellik mühendisliği & model eğitim scripti
├── app.py                      # Streamlit Web Uygulaması ana kodu
├── model_pipeline.pkl          # Eğitilmiş en iyi ML modeli ve veri boru hattı
├── requirements.txt            # Python kütüphane bağımlılıkları
├── .gitignore                  # Git dışı bırakma dosyası
└── README.md                   # Proje dokümantasyonu
```

---

## 🤝 Katkıda Bulunma
Her türlü geri bildirim, hata bildirimi ve geliştirme önerisi (Pull Request) memnuniyetle karşılanır.

---

## 📜 Lisans
Bu proje [MIT Lisansı](LICENSE) altında lisanslanmıştır.
