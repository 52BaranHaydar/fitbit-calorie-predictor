import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as bg
import plotly.figure_factory as ff
import joblib
import os

# --- Page Configuration ---
st.set_page_config(
    page_title="FitPulse AI - Fitbit Kalori & Aktivite Analitiği",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS Styling ---
st.markdown("""
<style>
    /* Global Styles */
    .main {
        background-color: #0e1117;
    }
    
    /* Header Gradient */
    .header-title {
        background: linear-gradient(90deg, #ff4b4b 0%, #ff8c00 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.4rem;
        margin-bottom: 0.2rem;
    }
    
    .sub-title {
        color: #a0aab2;
        font-size: 1.1rem;
        margin-bottom: 1.5rem;
    }
    
    /* Metric Cards */
    .metric-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        backdrop-filter: blur(10px);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-3px);
        border-color: #ff4b4b;
    }
    
    .metric-value {
        font-size: 2.0rem;
        font-weight: 700;
        color: #ffffff;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #8b9bb4;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* Prediction Box */
    .prediction-box {
        background: linear-gradient(135deg, rgba(255,75,75,0.15) 0%, rgba(255,140,0,0.15) 100%);
        border: 1px solid rgba(255,75,75,0.4);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin-top: 1rem;
    }

    .prediction-value {
        font-size: 3.5rem;
        font-weight: 900;
        color: #ff4b4b;
    }
    
    /* Advice Card */
    .advice-card {
        background: rgba(30, 41, 59, 0.7);
        border-left: 5px solid #10b981;
        border-radius: 8px;
        padding: 1.2rem;
        margin-top: 1rem;
        color: #e2e8f0;
    }
</style>
""", unsafe_allow_html=True)

# --- Helper Functions ---
@st.cache_data
def load_dataset():
    if os.path.exists("Daily_activity_clean.csv"):
        df = pd.read_csv("Daily_activity_clean.csv")
        if "rn" in df.columns:
            df = df.drop(columns=["rn"])
        df["ActivityDate"] = pd.to_datetime(df["ActivityDate"])
        df["DayOfWeek"] = df["ActivityDate"].dt.day_name()
        df["IsWeekend"] = df["DayOfWeek"].isin(["Saturday", "Sunday"]).astype(int)
        df["TotalActiveMinutes"] = (
            df["VeryActiveMinutes"] + df["FairlyActiveMinutes"] + df["LightlyActiveMinutes"]
        )
        df["ActiveRatio"] = df["TotalActiveMinutes"] / 1440.0
        df["IntensityWeightedMinutes"] = (
            df["VeryActiveMinutes"] * 3.0 + 
            df["FairlyActiveMinutes"] * 2.0 + 
            df["LightlyActiveMinutes"] * 1.0
        )
        df["StepsPerActiveMin"] = df["TotalSteps"] / (df["TotalActiveMinutes"] + 1.0)
        return df
    return None

def train_and_build_models(df):
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LinearRegression, Ridge, Lasso
    from sklearn.ensemble import (
        RandomForestRegressor,
        GradientBoostingRegressor,
        HistGradientBoostingRegressor,
        ExtraTreesRegressor
    )
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    df_model = df[df["TotalSteps"] > 0].copy()
    feature_cols = [
        "TotalSteps", "TotalDistance", "VeryActiveMinutes", "FairlyActiveMinutes",
        "LightlyActiveMinutes", "SedentaryMinutes", "TotalActiveMinutes", "IsWeekend",
        "ActiveRatio", "IntensityWeightedMinutes", "StepsPerActiveMin"
    ]
    X = df_model[feature_cols]
    y = df_model["Calories"]
    groups = df_model["Id"]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0, random_state=42),
        "Lasso": Lasso(alpha=0.1, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=150, max_depth=10, min_samples_leaf=2, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=5, random_state=42),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_depth=6, random_state=42),
        "Extra Trees": ExtraTreesRegressor(n_estimators=150, max_depth=10, random_state=42)
    }

    results = []
    trained_pipelines = {}

    for name, model in models.items():
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("model", model)
        ])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
        results.append({
            "model": name,
            "MAE": round(float(mae), 2),
            "RMSE": round(float(rmse), 2),
            "R2": round(float(r2), 4),
            "MAPE (%)": round(float(mape), 2)
        })
        trained_pipelines[name] = pipe

    results_df = pd.DataFrame(results).sort_values(by="R2", ascending=False)
    best_model_name = results_df.iloc[0]["model"]
    best_pipeline = trained_pipelines[best_model_name]

    return {
        "best_model_name": best_model_name,
        "pipeline": best_pipeline,
        "feature_cols": feature_cols,
        "benchmark": results,
        "all_pipelines": trained_pipelines
    }

@st.cache_resource
def get_or_train_model(_df):
    if os.path.exists("model_pipeline.pkl"):
        try:
            return joblib.load("model_pipeline.pkl")
        except Exception:
            pass
    # Fallback to dynamic training if pickle unpickling fails due to python version mismatch
    return train_and_build_models(_df)

def main():
    df = load_dataset()
    if df is None:
        st.error("❌ 'Daily_activity_clean.csv' bulunamadı. Lütfen dosyanın proje dizininde olduğunu kontrol edin.")
        return

    model_data = get_or_train_model(df)

    # --- Header ---
    st.markdown('<div class="header-title">🔥 FitPulse AI - Fitbit Aktivite & Kalori Analitik Platformu</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Yapay zeka destekli günlük kalori tahmini, etkileşimli aktivite analizi ve model kıyaslama paneli</div>', unsafe_allow_html=True)

    # --- Sidebar ---
    st.sidebar.image("https://img.icons8.com/isometric-folders/100/fire-element.png", width=70)
    st.sidebar.title("📌 Kontrol Paneli")
    
    app_mode = st.sidebar.radio(
        "Modül Seçin:",
        [
            "🏠 Genel Bakış & Özet",
            "📊 Etkileşimli Keşifsel Analiz (EDA)",
            "🔥 Canlı Kalori Tahmin Motoru",
            "🤖 Model Benchmark & Analiz",
            "📁 Toplu CSV Tahmin Motoru"
        ]
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("ℹ️ Proje Hakkında")
    st.sidebar.info(
        "Bu uygulama, Fitbit kullanıcılarının adım, mesafe ve aktif süre verilerini işleyerek "
        "harcanan kalori miktarını **Makine Öğrenimi (ML)** algoritmaları ile yüksek hassasiyetle tahmin eder."
    )

    # ==========================================
    # TAB 1: GENEL BAKIŞ & ÖZET
    # ==========================================
    if app_mode == "🏠 Genel Bakış & Özet":
        st.subheader("📋 Veri Seti İstatistikleri & Özet")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{df['Id'].nunique()}</div>
                <div class="metric-label">Tekil Kullanıcı</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{len(df):,}</div>
                <div class="metric-label">Günlük Kayıt</div>
            </div>
            """, unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{int(df['TotalSteps'].mean()):,}</div>
                <div class="metric-label">Ortalama Adım</div>
            </div>
            """, unsafe_allow_html=True)
        with c4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{int(df['Calories'].mean()):,}</div>
                <div class="metric-label">Ortalama Kalori</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        
        st.subheader("🔍 Veri İnceleme & Filtreleme")
        col_f1, col_f2 = st.columns([1, 3])
        with col_f1:
            min_steps = st.slider("Minimum Adım Filtresi:", 0, 20000, 0, step=500)
        with col_f2:
            filtered_df = df[df["TotalSteps"] >= min_steps]
            st.write(f"Görüntülenen Kayıt Sayısı: **{len(filtered_df)}** / {len(df)}")
            st.dataframe(filtered_df.head(15), use_container_width=True)

        st.subheader("📊 Değişkenlerin İstatistiksel Özeti")
        st.dataframe(df.describe().T[["mean", "std", "min", "50%", "max"]].style.format("{:.2f}"), use_container_width=True)

    # ==========================================
    # TAB 2: ETKİLEŞİMLİ EDA
    # ==========================================
    elif app_mode == "📊 Etkileşimli Keşifsel Analiz (EDA)":
        st.subheader("📊 Etkileşimli Veri Görselleştirme (EDA)")
        
        eda_tab1, eda_tab2, eda_tab3 = st.tabs(["🔥 Korelasyon & İlişkiler", "📈 Zaman Serisi & Günlük Trend", "📊 Dağılımlar"])
        
        with eda_tab1:
            col1, col2 = st.columns(2)
            with col1:
                st.write("#### Değişkenler Arası Korelasyon Haritası")
                corr_cols = ["TotalSteps", "TotalDistance", "VeryActiveMinutes", "FairlyActiveMinutes", "LightlyActiveMinutes", "SedentaryMinutes", "TotalActiveMinutes", "Calories"]
                corr_matrix = df[corr_cols].corr()
                fig_corr = px.imshow(
                    corr_matrix,
                    text_auto=".2f",
                    color_continuous_scale="Viridis",
                    aspect="auto",
                    title="Korelasyon Matrisi"
                )
                st.plotly_chart(fig_corr, use_container_width=True)
                
            with col2:
                st.write("#### Adım Sayısı vs Kalori Harcaması")
                fig_scatter = px.scatter(
                    df[df["TotalSteps"] > 0],
                    x="TotalSteps",
                    y="Calories",
                    color="VeryActiveMinutes",
                    size="TotalDistance",
                    hover_data=["DayOfWeek"],
                    color_continuous_scale="Sunset",
                    title="Adım vs Kalori (Renk: Çok Aktif Dakika)"
                )
                st.plotly_chart(fig_scatter, use_container_width=True)

        with eda_tab2:
            st.write("#### Tarihe Göre Ortalama Kalori ve Adım Değişimi")
            daily_avg = df.groupby("ActivityDate")[["Calories", "TotalSteps"]].mean().reset_index()
            
            fig_line = px.line(
                daily_avg,
                x="ActivityDate",
                y="Calories",
                title="Zaman İçinde Ortalama Kalori Trendi",
                line_shape="spline"
            )
            fig_line.update_traces(line_color="#ff4b4b", line_width=3)
            st.plotly_chart(fig_line, use_container_width=True)
            
            st.write("#### Haftanın Günlerine Göre Ortalama Kalori Harcaması")
            day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            day_avg = df.groupby("DayOfWeek")["Calories"].mean().reindex(day_order).reset_index()
            fig_bar_day = px.bar(
                day_avg,
                x="DayOfWeek",
                y="Calories",
                color="Calories",
                color_continuous_scale="Tealgrn",
                title="Gün Bazlı Ortalama Kalori Harcaması"
            )
            st.plotly_chart(fig_bar_day, use_container_width=True)

        with eda_tab3:
            st.write("#### Özelliklerin Dağılımları")
            selected_feature = st.selectbox(
                "İncelemek İstediğiniz Değişkeni Seçin:",
                ["TotalSteps", "TotalDistance", "VeryActiveMinutes", "FairlyActiveMinutes", "LightlyActiveMinutes", "SedentaryMinutes", "Calories"]
            )
            fig_hist = px.histogram(
                df,
                x=selected_feature,
                marginal="box",
                color_discrete_sequence=["#00d2ff"],
                title=f"{selected_feature} Histogram ve Kutu Grafiği"
            )
            st.plotly_chart(fig_hist, use_container_width=True)

    # ==========================================
    # TAB 3: CANLI KALORİ TAHMİN MOTORU
    # ==========================================
    elif app_mode == "🔥 Canlı Kalori Tahmin Motoru":
        st.subheader("⚡ Yapay Zeka Canlı Kalori Tahmin Hesaplayıcısı")
        st.write("Günlük fiziksel aktivite değerlerinizi girerek harcanan kalori miktarını anında tahmin edin.")

        selected_model_name = st.selectbox(
            "🔮 Kullanılacak ML Modelini Seçin:",
            list(model_data["all_pipelines"].keys()),
            index=list(model_data["all_pipelines"].keys()).index(model_data["best_model_name"])
        )
        active_pipeline = model_data["all_pipelines"][selected_model_name]

        col_in1, col_in2, col_in3 = st.columns(3)

        with col_in1:
            st.markdown("#### 👟 Adım ve Mesafe")
            steps = st.number_input("Günlük Adım Sayısı (Total Steps):", min_value=0, max_value=40000, value=8500, step=500)
            distance = st.number_input("Toplam Mesafe (km):", min_value=0.0, max_value=30.0, value=6.2, step=0.1)
            is_weekend_str = st.radio("Gün Tipi:", ["Hafta İçi", "Hafta Sonu"], horizontal=True)
            is_weekend = 1 if is_weekend_str == "Hafta Sonu" else 0

        with col_in2:
            st.markdown("#### ⏱️ Yüksek & Orta Aktif Süreler")
            very_active = st.slider("Çok Aktif Dakika (Very Active):", 0, 180, 25)
            fairly_active = st.slider("Orta Aktif Dakika (Fairly Active):", 0, 180, 15)

        with col_in3:
            st.markdown("#### 🛌 Hafif Aktif & Hareketsiz Süreler")
            lightly_active = st.slider("Hafif Aktif Dakika (Lightly Active):", 0, 480, 210)
            sedentary = st.slider("Hareketsiz Dakika (Sedentary):", 0, 1440, 720)

        # Automatic feature calculation
        total_active = very_active + fairly_active + lightly_active
        active_ratio = total_active / 1440.0
        intensity_weighted = very_active * 3.0 + fairly_active * 2.0 + lightly_active * 1.0
        steps_per_active = steps / (total_active + 1.0)

        input_dict = {
            "TotalSteps": [steps],
            "TotalDistance": [distance],
            "VeryActiveMinutes": [very_active],
            "FairlyActiveMinutes": [fairly_active],
            "LightlyActiveMinutes": [lightly_active],
            "SedentaryMinutes": [sedentary],
            "TotalActiveMinutes": [total_active],
            "IsWeekend": [is_weekend],
            "ActiveRatio": [active_ratio],
            "IntensityWeightedMinutes": [intensity_weighted],
            "StepsPerActiveMin": [steps_per_active]
        }
        input_df = pd.DataFrame(input_dict)

        if st.button("🚀 Tahmin Et!", type="primary", use_container_width=True):
            predicted_calories = active_pipeline.predict(input_df)[0]
            
            st.markdown(f"""
            <div class="prediction-box">
                <div style="color: #a0aab2; font-size: 1.2rem;">Tahmin Edilen Günlük Kalori Harcaması</div>
                <div class="prediction-value">{int(predicted_calories):,} kcal</div>
                <div style="color: #10b981; font-weight: 600; margin-top: 0.5rem;">
                    Model: {selected_model_name} (Tahmini Hata Payı: ±380 kcal)
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Fitness Advice Generator
            st.markdown('<div class="advice-card">', unsafe_allow_html=True)
            st.markdown("#### 💡 Akıllı Aktivite İpucu & Analiz")
            if steps < 5000:
                st.warning("⚠️ **Hareketsiz Gün**: Adım sayınız 5,000'in altında. Günlük kalori yakımınızı %20 artırmak için tempolu bir 30 dakikalık yürüyüş ekleyebilirsiniz!")
            elif steps >= 10000:
                st.success("🌟 **Tebrikler!**: 10,000 adım hedefini aştınız! Yüksek düzeyde aktif bir gün geçirdiniz.")
            else:
                st.info("👍 **İyi Seviye**: Adım sayınız ortalama seviyede. Günlük 10.000 adım hedefine ulaşmak için akşam yürüyüşü yapabilirsiniz.")
            st.markdown('</div>', unsafe_allow_html=True)

    # ==========================================
    # TAB 4: MODEL BENCHMARK & ANALİZ
    # ==========================================
    elif app_mode == "🤖 Model Benchmark & Analiz":
        st.subheader("🤖 Makine Öğrenimi Model Performans Benchmarking")

        benchmark_df = pd.DataFrame(model_data["benchmark"]).sort_values(by="R2", ascending=False)
        
        st.write("#### 🏆 Modellerin Hata ve Başarı Metrikleri")
        st.dataframe(
            benchmark_df.style.highlight_max(subset=["R2"], color="#10b981").highlight_min(subset=["MAE", "RMSE", "MAPE (%)"], color="#10b981"),
            use_container_width=True
        )

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            fig_r2 = px.bar(
                benchmark_df,
                x="model",
                y="R2",
                color="R2",
                color_continuous_scale="Purples",
                title="Modellerin R² (Açıklayıcılık Oranı) Skorları"
            )
            st.plotly_chart(fig_r2, use_container_width=True)

        with col_b2:
            fig_mae = px.bar(
                benchmark_df,
                x="model",
                y="MAE",
                color="MAE",
                color_continuous_scale="Reds_r",
                title="Modellerin MAE (Ortalama Mutlak Hata) Skorları"
            )
            st.plotly_chart(fig_mae, use_container_width=True)

        # Feature Importance Visualization
        st.write("#### 🌲 Ağaç Tabanlı Model Özellik Önem Dereceleri (Feature Importance)")
        rf_pipe = model_data["all_pipelines"].get("Random Forest")
        if rf_pipe and hasattr(rf_pipe.named_steps["model"], "feature_importances_"):
            importances = rf_pipe.named_steps["model"].feature_importances_
            feature_names = model_data["feature_cols"]
            imp_df = pd.DataFrame({"Özellik": feature_names, "Önem Derecesi": importances}).sort_values(by="Önem Derecesi", ascending=True)
            
            fig_imp = px.bar(
                imp_df,
                x="Önem Derecesi",
                y="Özellik",
                orientation="h",
                color="Önem Derecesi",
                color_continuous_scale="Viridis",
                title="Random Forest - Değişken Önem Sıralaması"
            )
            st.plotly_chart(fig_imp, use_container_width=True)

    # ==========================================
    # TAB 5: TOPLU CSV TAHMİN MOTORU
    # ==========================================
    elif app_mode == "📁 Toplu CSV Tahmin Motoru":
        st.subheader("📁 Toplu Fitbit Veri Dosyası (CSV) Tahmini")
        st.write("Fitbit aktivite CSV dosyanızı sürükleyip bırakarak tüm veriler için tek tıkla kalori tahmini alın.")

        uploaded_file = st.file_uploader("Fitbit CSV Dosyası Yükleyin:", type=["csv"])

        if uploaded_file is not None:
            user_csv = pd.read_csv(uploaded_file)
            st.success(f"Dosya başarıyla yüklendi: **{len(user_csv)} satır** tespit edildi.")
            st.dataframe(user_csv.head(5), use_container_width=True)

            required_cols = ["TotalSteps", "TotalDistance", "VeryActiveMinutes", "FairlyActiveMinutes", "LightlyActiveMinutes", "SedentaryMinutes"]
            missing_reqs = [c for c in required_cols if c not in user_csv.columns]

            if missing_reqs:
                st.error(f"❌ Yüklenen CSV dosyasında şu gerekli sütunlar eksik: {missing_reqs}")
            else:
                if st.button("⚙️ Toplu Tahmin Yap", type="primary"):
                    test_df = user_csv.copy()
                    
                    if "ActivityDate" in test_df.columns:
                        test_df["ActivityDate"] = pd.to_datetime(test_df["ActivityDate"])
                        test_df["DayOfWeek"] = test_df["ActivityDate"].dt.day_name()
                        test_df["IsWeekend"] = test_df["DayOfWeek"].isin(["Saturday", "Sunday"]).astype(int)
                    else:
                        test_df["IsWeekend"] = 0
                        
                    test_df["TotalActiveMinutes"] = (
                        test_df["VeryActiveMinutes"] + test_df["FairlyActiveMinutes"] + test_df["LightlyActiveMinutes"]
                    )
                    test_df["ActiveRatio"] = test_df["TotalActiveMinutes"] / 1440.0
                    test_df["IntensityWeightedMinutes"] = (
                        test_df["VeryActiveMinutes"] * 3.0 + 
                        test_df["FairlyActiveMinutes"] * 2.0 + 
                        test_df["LightlyActiveMinutes"] * 1.0
                    )
                    test_df["StepsPerActiveMin"] = test_df["TotalSteps"] / (test_df["TotalActiveMinutes"] + 1.0)
                    
                    pipeline = model_data["pipeline"]
                    feature_cols = model_data["feature_cols"]
                    
                    predictions = pipeline.predict(test_df[feature_cols])
                    user_csv["Predicted_Calories"] = np.round(predictions, 1)

                    st.write("### 🎯 Tahmin Sonuçları")
                    st.dataframe(user_csv.head(10), use_container_width=True)

                    # Download CSV
                    csv_data = user_csv.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Tahminli CSV Dosyasını İndir",
                        data=csv_data,
                        file_name="fitbit_kalori_tahminleri.csv",
                        mime="text/csv"
                    )

if __name__ == "__main__":
    main()
