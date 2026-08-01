import pandas as pd
import numpy as np
import joblib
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

def engineer_features(df):
    df = df.copy()
    
    # Clean duplicates & column names
    if "rn" in df.columns:
        df = df.drop(columns=["rn"])
        
    df["ActivityDate"] = pd.to_datetime(df["ActivityDate"])
    df["DayOfWeek"] = df["ActivityDate"].dt.day_name()
    df["IsWeekend"] = df["DayOfWeek"].isin(["Saturday", "Sunday"]).astype(int)
    
    # Active minutes combined
    df["TotalActiveMinutes"] = (
        df["VeryActiveMinutes"] + df["FairlyActiveMinutes"] + df["LightlyActiveMinutes"]
    )
    
    # Advanced features
    df["ActiveRatio"] = df["TotalActiveMinutes"] / 1440.0
    df["IntensityWeightedMinutes"] = (
        df["VeryActiveMinutes"] * 3.0 + 
        df["FairlyActiveMinutes"] * 2.0 + 
        df["LightlyActiveMinutes"] * 1.0
    )
    df["StepsPerActiveMin"] = df["TotalSteps"] / (df["TotalActiveMinutes"] + 1.0)
    
    return df

def main():
    print("Loading data...")
    df = pd.read_csv("Daily_activity_clean.csv")
    df = engineer_features(df)
    
    # Filter non-zero steps for model training
    df_model = df[df["TotalSteps"] > 0].copy()
    
    feature_cols = [
        "TotalSteps",
        "TotalDistance",
        "VeryActiveMinutes",
        "FairlyActiveMinutes",
        "LightlyActiveMinutes",
        "SedentaryMinutes",
        "TotalActiveMinutes",
        "IsWeekend",
        "ActiveRatio",
        "IntensityWeightedMinutes",
        "StepsPerActiveMin"
    ]
    
    X = df_model[feature_cols]
    y = df_model["Calories"]
    groups = df_model["Id"]
    
    # Train-test split based on GroupShuffleSplit (User ID level)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))
    
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0, random_state=42),
        "Lasso": Lasso(alpha=0.1, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=10, min_samples_leaf=2, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42),
        "Extra Trees": ExtraTreesRegressor(n_estimators=300, max_depth=10, random_state=42)
    }

    # Optional XGBoost import if libomp is present
    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)
    except Exception as e:
        print(f"Note: XGBoost skipped ({e})")
    
    results = []
    trained_pipelines = {}
    
    print("\n--- Model Benchmark Results ---")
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
        print(f"{name:22s} | MAE: {mae:6.2f} | RMSE: {rmse:6.2f} | R2: {r2:6.4f} | MAPE: {mape:5.2f}%")
    
    results_df = pd.DataFrame(results).sort_values(by="R2", ascending=False)
    best_model_name = results_df.iloc[0]["model"]
    best_pipeline = trained_pipelines[best_model_name]
    
    print(f"\n🏆 Best Model Selected: {best_model_name}")
    
    # Save artifacts
    model_data = {
        "best_model_name": best_model_name,
        "pipeline": best_pipeline,
        "feature_cols": feature_cols,
        "benchmark": results,
        "all_pipelines": trained_pipelines
    }
    
    joblib.dump(model_data, "model_pipeline.pkl")
    print("Successfully saved model_pipeline.pkl!")

if __name__ == "__main__":
    main()
