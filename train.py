"""One-time script to train the StockSense Random Forest model and save model.joblib."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURES = [
    "Open", "High", "Low", "Close", "Volume",
    "Return_1d", "Return_5d", "MA_5", "MA_10", "MA_20",
    "Volatility_5d", "Volume_Change",
]

DATASET_PATH = Path("RELIANCE_NS_stock_dataset.csv")
MODEL_PATH = Path("model.joblib")


def build_training_data(csv_path: Path) -> pd.DataFrame:
    data = pd.read_csv(csv_path, parse_dates=["Date"], index_col="Date")
    df = data[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
    df["Return_1d"] = df["Close"].pct_change()
    df["Return_5d"] = df["Close"].pct_change(5)
    df["MA_5"] = df["Close"].rolling(5).mean()
    df["MA_10"] = df["Close"].rolling(10).mean()
    df["MA_20"] = df["Close"].rolling(20).mean()
    df["Volatility_5d"] = df["Return_1d"].rolling(5).std()
    df["Volume_Change"] = df["Volume"].pct_change()
    df["Target_Next_Close"] = df["Close"].shift(-1)
    df = df.replace([np.inf, -np.inf], np.nan)
    return df.dropna(subset=FEATURES + ["Target_Next_Close"]).copy()


def main() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Missing dataset: {DATASET_PATH}")

    model_data = build_training_data(DATASET_PATH)
    split_index = int(len(model_data) * 0.8)

    X = model_data[FEATURES]
    y = model_data["Target_Next_Close"]
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    model = RandomForestRegressor(
        n_estimators=150,
        random_state=42,
        min_samples_leaf=2,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    r2 = r2_score(y_test, preds)

    joblib.dump(model, MODEL_PATH)
    print(f"Saved {MODEL_PATH} (train={len(X_train)}, test={len(X_test)})")
    print(f"Test metrics -> MAE: {mae:.4f}, RMSE: {rmse:.4f}, R2: {r2:.4f}")


if __name__ == "__main__":
    main()
