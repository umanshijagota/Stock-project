"""StockSense Gradio inference app. Loads the pre-trained model once at startup."""

from pathlib import Path
import os

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import yfinance as yf

FEATURES = [
    "Open", "High", "Low", "Close", "Volume",
    "Return_1d", "Return_5d", "MA_5", "MA_10", "MA_20",
    "Volatility_5d", "Volume_Change",
]

MODEL_PATH = Path("model.joblib")
DATASET_PATH = Path("RELIANCE_NS_stock_dataset.csv")
PREDICTIONS_PATH = Path("RELIANCE_NS_test_predictions.csv")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "model.joblib not found. Run `python train.py` once to generate it."
    )

# Load model artifact once at startup (no training in the runtime path)
MODEL = joblib.load(MODEL_PATH)


def compute_features(data: pd.DataFrame) -> pd.DataFrame:
    """Compute rolling and return features from OHLCV history."""
    df = data[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
    df["Return_1d"] = df["Close"].pct_change()
    df["Return_5d"] = df["Close"].pct_change(5)
    df["MA_5"] = df["Close"].rolling(5).mean()
    df["MA_10"] = df["Close"].rolling(10).mean()
    df["MA_20"] = df["Close"].rolling(20).mean()
    df["Volatility_5d"] = df["Return_1d"].rolling(5).std()
    df["Volume_Change"] = df["Volume"].pct_change()
    return df.replace([np.inf, -np.inf], np.nan)


def load_market_data(ticker: str, period: str = "6mo") -> tuple[pd.DataFrame, str]:
    """Fetch recent OHLCV data via yfinance, falling back to local CSV for RELIANCE.NS."""
    symbol = ticker.strip().upper() or "RELIANCE.NS"
    try:
        data = yf.Ticker(symbol).history(period=period, interval="1d", auto_adjust=True)
        if not data.empty:
            data.index = pd.to_datetime(data.index).tz_localize(None)
            return data[["Open", "High", "Low", "Close", "Volume"]].dropna(), "yfinance (live)"
    except Exception:
        pass

    if DATASET_PATH.exists() and symbol == "RELIANCE.NS":
        data = pd.read_csv(DATASET_PATH, parse_dates=["Date"], index_col="Date")
        return data[["Open", "High", "Low", "Close", "Volume"]].dropna(), "local CSV fallback"

    raise ValueError(f"Could not load market data for '{symbol}'.")


def predict_stock(ticker: str) -> tuple[str, go.Figure]:
    """Run inference for the latest available trading session and build a Plotly chart."""
    symbol = ticker.strip().upper() or "RELIANCE.NS"
    raw_data, source = load_market_data(symbol)
    featured = compute_features(raw_data).dropna(subset=FEATURES)
    if featured.empty:
        raise ValueError("Not enough rows to compute rolling features (need at least 21 trading days).")

    latest_row = featured.iloc[[-1]]
    next_close = float(MODEL.predict(latest_row[FEATURES])[0])
    latest_close = float(raw_data["Close"].iloc[-1])
    latest_date = str(raw_data.index[-1].date())
    delta = next_close - latest_close
    delta_pct = (delta / latest_close) * 100

    summary = (
        f"### {symbol} ({source})\n"
        f"- **Latest Close ({latest_date}):** {latest_close:,.2f}\n"
        f"- **Estimated Next-Session Close:** {next_close:,.2f} ({delta:+,.2f} / {delta_pct:+.2f}%)"
    )

    fig = go.Figure()
    recent = raw_data.tail(90)
    fig.add_trace(go.Scatter(x=recent.index, y=recent["Close"], mode="lines", name="Close"))
    if PREDICTIONS_PATH.exists() and symbol == "RELIANCE.NS":
        preds = pd.read_csv(PREDICTIONS_PATH, parse_dates=["Date"], index_col="Date").tail(90)
        fig.add_trace(go.Scatter(
            x=preds.index,
            y=preds["Predicted"],
            mode="lines",
            name="Backtest Predicted",
            line=dict(dash="dot"),
        ))
    fig.update_layout(
        title=f"{symbol} — Recent Closing Price",
        xaxis_title="Date",
        yaxis_title="Price",
        template="plotly_white",
        height=400,
    )
    return summary, fig


with gr.Blocks(title="StockSense Predictor") as demo:
    gr.Markdown(
        "# StockSense — Next-Session Close Predictor\n"
        "*Educational use only. Stock-price estimates are uncertain and not investment advice.*"
    )
    with gr.Row():
        ticker_in = gr.Textbox(value="RELIANCE.NS", label="Ticker Symbol")
        run_btn = gr.Button("Predict Next Close", variant="primary")
    summary_out = gr.Markdown()
    chart_out = gr.Plot()

    run_btn.click(fn=predict_stock, inputs=ticker_in, outputs=[summary_out, chart_out])
    demo.load(fn=predict_stock, inputs=ticker_in, outputs=[summary_out, chart_out])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
