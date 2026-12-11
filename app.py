import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score

# --- 1. PAGE CONFIG ---
st.set_page_config(
    page_title="PulseStock • Trend Classifier",
    page_icon="📈",
    layout="wide"
)

st.title("📈 PulseStock: ML Stock Trend & Momentum Classifier")
st.markdown(
    "Predicts **next-day price direction (UP vs. DOWN)** using technical indicators "
    "and a chronological Random Forest model—with zero look-ahead data leakage."
)

# --- 2. SIDEBAR CONTROLS ---
st.sidebar.header("⚙️ Model & Stock Settings")
ticker = st.sidebar.text_input(
    "Stock Ticker (Use .NS for NSE India)",
    value="TCS.NS",
    help="Examples: RELIANCE.NS, HDFCBANK.NS, INFY.NS, AAPL, MSFT"
).upper().strip()

period = st.sidebar.selectbox("Historical Data Window", ["2y", "5y", "10y"], index=1)
n_estimators = st.sidebar.slider("Random Forest Trees", 50, 300, 150, step=50)
confidence_threshold = st.sidebar.slider("Signal Confidence Threshold", 0.50, 0.70, 0.55, step=0.05)

# --- 3. DATA FETCHING & FEATURE ENGINEERING ---
@st.cache_data(ttl=3600)
def load_and_engineer_data(symbol: str, hist_period: str) -> pd.DataFrame:
    df = yf.download(symbol, period=hist_period, progress=False)
    if df.empty:
        return pd.DataFrame()
    
    # Flatten MultiIndex columns if returned by yfinance
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    data = df[["Open", "High", "Low", "Close", "Volume"]].copy()

    # Feature 1 & 2: Moving Average Ratios (Trend)
    data["SMA_10"] = data["Close"].rolling(10).mean()
    data["SMA_50"] = data["Close"].rolling(50).mean()
    data["Price_to_SMA10"] = data["Close"] / data["SMA_10"]
    data["SMA_Ratio"] = data["SMA_10"] / data["SMA_50"]

    # Feature 3: Daily Return & Volatility (Risk/Momentum)
    data["Daily_Return"] = data["Close"].pct_change()
    data["Volatility_10d"] = data["Daily_Return"].rolling(10).std()

    # Feature 4: Relative Strength Index - RSI (Overbought/Oversold)
    delta = data["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    data["RSI_14"] = 100 - (100 / (1 + rs))

    # Feature 5: Volume Spike Ratio
    data["Volume_Ratio"] = data["Volume"] / data["Volume"].rolling(10).mean()

    # Target: 1 if Tomorrow's Close > Today's Close, else 0
    data["Target"] = (data["Close"].shift(-1) > data["Close"]).astype(int)

    return data.dropna()

df = load_and_engineer_data(ticker, period)

if df.empty or len(df) < 100:
    st.error(f"Could not fetch enough data for **{ticker}**. Check the ticker symbol (e.g., `RELIANCE.NS` or `AAPL`).")
    st.stop()

# --- 4. CHRONOLOGICAL TRAIN / TEST SPLIT (NO DATA LEAKAGE) ---
features = ["Price_to_SMA10", "SMA_Ratio", "Daily_Return", "Volatility_10d", "RSI_14", "Volume_Ratio"]
X = df[features]
y = df["Target"]

split_idx = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

model = RandomForestClassifier(
    n_estimators=n_estimators,
    max_depth=6,
    min_samples_split=20,
    random_state=42
)
model.fit(X_train, y_train)

# Evaluate on unseen test period
test_probs = model.predict_proba(X_test)[:, 1]
test_preds = (test_probs >= confidence_threshold).astype(int)
acc = accuracy_score(y_test, test_preds)
prec = precision_score(y_test, test_preds, zero_division=0)

# Predict Next Trading Day using latest available candle
latest_features = X.iloc[[-1]]
next_up_prob = model.predict_proba(latest_features)[0][1]
signal = "BULLISH (UP) 🟢" if next_up_prob >= confidence_threshold else "BEARISH / HOLD (DOWN) 🔴"

# --- 5. KPI DASHBOARD ---
latest_close = float(df["Close"].iloc[-1])
prev_close = float(df["Close"].iloc[-2])
day_change = ((latest_close - prev_close) / prev_close) * 100

col1, col2, col3, col4 = st.columns(4)
col1.metric("Latest Close", f"{latest_close:,.2f}", f"{day_change:+.2f}%")
col2.metric("Next-Day Signal", signal, f"UP Prob: {next_up_prob:.1%}")
col3.metric("Test Accuracy (Out-of-Sample)", f"{acc:.1%}")
col4.metric("Bullish Precision", f"{prec:.1%}", help="When model predicts UP, how often it was right")

# --- 6. INTERACTIVE PRICE & MOVING AVERAGE CHART ---
st.subheader(f"{ticker} — Price Action & Moving Averages (Last 180 Trading Days)")
recent_df = df.tail(180)

fig = go.Figure()
fig.add_trace(go.Scatter(x=recent_df.index, y=recent_df["Close"], name="Close Price", line=dict(color="#00CC96", width=2)))
fig.add_trace(go.Scatter(x=recent_df.index, y=recent_df["SMA_10"], name="10-Day SMA", line=dict(color="#FFA15A", width=1.5, dash="dot")))
fig.add_trace(go.Scatter(x=recent_df.index, y=recent_df["SMA_50"], name="50-Day SMA", line=dict(color="#636EFA", width=1.5)))
fig.update_layout(height=420, margin=dict(l=10, r=10, t=20, b=10), hovermode="x unified")
st.plotly_chart(fig, use_container_width=True)

# --- 7. EXPLAINABILITY: FEATURE IMPORTANCE & RECENT SIGNALS ---
left, right = st.columns([1, 1.3])

with left:
    st.subheader("🔍 What Drives the Model?")
    importance_df = pd.DataFrame({
        "Indicator": features,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=True)
    st.bar_chart(importance_df.set_index("Indicator"))

with right:
    st.subheader("📋 Recent Technical Indicators")
    display_cols = ["Close", "RSI_14", "Volatility_10d", "Volume_Ratio", "Target"]
    st.dataframe(df[display_cols].tail(8).round(3), use_container_width=True)

st.caption("⚠️ Disclaimer: Built for educational and portfolio demonstration purposes only—not financial advice.")