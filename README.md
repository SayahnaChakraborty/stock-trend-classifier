# 📈 PulseStock: ML Stock Trend & Momentum Classifier

An interactive machine learning dashboard that fetches live market data and predicts **next-day stock price direction (UP vs. DOWN)** using engineered technical indicators and a Random Forest Classifier.

## Key Engineering Highlights
- **Zero Data Leakage:** Uses a strict chronological 80/20 train-test split (`iloc[:split_idx]`) rather than random shuffling so future prices never leak into training data.
- **Scale-Invariant Features:** Uses ratios (`Close / SMA_10`, `SMA_10 / SMA_50`, `Volume_Ratio`, `RSI_14`) instead of raw prices so the model generalizes across multi-year price regimes.
- **Confidence Thresholding:** Allows tuning probability thresholds to prioritize **Precision** over raw accuracy—critical in financial signals to reduce false positives.

## Tech Stack
Python, Streamlit, scikit-learn, yfinance, pandas, NumPy, Plotly

## Run Locally
```bash
git clone [https://github.com/SayahnaChakraborty/stock-trend-classifier.git](https://github.com/SayahnaChakraborty/stock-trend-classifier.git)
cd stock-trend-classifier
pip install -r requirements.txt
streamlit run app.py