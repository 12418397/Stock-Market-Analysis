import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import ttest_ind

plt.style.use("dark_background")

data = yf.download("^NSEI", start="2018-01-01", end="2024-01-01")
data = data.dropna()
data.columns = data.columns.get_level_values(0)

data["MA20"] = data["Close"].rolling(20).mean()
data["MA50"] = data["Close"].rolling(50).mean()
data["MA200"] = data["Close"].rolling(200).mean()

data["Daily Return"] = data["Close"].pct_change()

data["Market_State"] = "Sideways"
data.loc[data["MA50"] > data["MA200"], "Market_State"] = "Bullish"
data.loc[data["MA50"] < data["MA200"], "Market_State"] = "Bearish"

data["Signal"] = 0
data.loc[(data["Market_State"] == "Bullish") & (data["Close"] > data["MA20"]), "Signal"] = 1
data.loc[(data["Market_State"] == "Bearish") & (data["Close"] < data["MA20"]), "Signal"] = -1
data["Position"] = data["Signal"].diff()

data["Signal_Strength"] = abs(data["Close"] - data["MA50"])

plt.figure(figsize=(16,8))
plt.plot(data["Close"], label="Price", color="cyan")
plt.plot(data["MA20"], label="MA20", linestyle="--", color="yellow")
plt.plot(data["MA50"], label="MA50", linestyle="--", color="orange")
plt.plot(data["MA200"], label="MA200", linestyle="--", color="magenta")

buy = data[data["Position"] == 1]
sell = data[data["Position"] == -1]

plt.scatter(buy.index, buy["Close"], color="green", marker="^", s=120, label="Buy")
plt.scatter(sell.index, sell["Close"], color="red", marker="v", s=120, label="Sell")

plt.fill_between(data.index, data["Close"], data["MA50"], where=(data["Close"] > data["MA50"]), color="green", alpha=0.1)
plt.fill_between(data.index, data["Close"], data["MA50"], where=(data["Close"] < data["MA50"]), color="red", alpha=0.1)

plt.title("Market Trend & Trading Signals")
plt.legend()
plt.grid(alpha=0.3)
plt.show(block=True)

data["Cumulative Return"] = (1 + data["Daily Return"]).cumprod()
data["Strategy Return"] = data["Signal"].shift(1) * data["Daily Return"]
data["Strategy Cumulative"] = (1 + data["Strategy Return"]).cumprod()

plt.figure(figsize=(12,6))
plt.plot(data["Cumulative Return"], label="Market", color="cyan")
plt.plot(data["Strategy Cumulative"], label="Strategy", color="green")
plt.title("Strategy vs Market")
plt.legend()
plt.grid()
plt.show(block=True)

rolling_max = data["Cumulative Return"].cummax()
drawdown = data["Cumulative Return"] / rolling_max - 1

plt.figure(figsize=(12,6))
plt.plot(drawdown, color="red")
plt.title("Drawdown (Risk)")
plt.grid()
plt.show(block=True)

sharpe = (data["Strategy Return"].mean() / data["Strategy Return"].std()) * np.sqrt(252)
print("\nSharpe Ratio:", sharpe)

latest = data.iloc[-1]
print("\n--- FINAL MARKET ANALYSIS ---")
print("Market State:", latest["Market_State"])
print("Signal:", "BUY" if latest["Signal"] == 1 else "SELL")
print("Signal Strength:", round(latest["Signal_Strength"], 2))
print("Sharpe Ratio:", round(sharpe, 2))

X = data[["Open"]]
y = data["Close"]

model = LinearRegression()
model.fit(X, y)
y_pred = model.predict(X)

print("\nMSE:", mean_squared_error(y, y_pred))
print("R2:", r2_score(y, y_pred))

tickers = ["^NSEI", "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS"]
multi_data = yf.download(tickers, start="2018-01-01", end="2024-01-01")["Close"]
multi_data = multi_data.dropna()

normalized = multi_data / multi_data.iloc[0] * 100

plt.figure(figsize=(16,8))
for col in normalized.columns:
    plt.plot(normalized[col], label=col)

plt.title("Multi Stock Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.show(block=True)

returns = multi_data.pct_change().dropna()

plt.figure(figsize=(8,6))
sns.heatmap(returns.corr(), annot=True, cmap="RdYlGn")
plt.title("Correlation (Returns)")
plt.show(block=True)

total_return = (multi_data.iloc[-1] / multi_data.iloc[0] - 1) * 100
print("\nTotal Returns:\n", total_return)

returns_mean = returns.mean() * 252
risk = returns.std() * (252 ** 0.5)

plt.figure(figsize=(8,6))
plt.scatter(risk, returns_mean, color="cyan")

for i in range(len(risk)):
    plt.text(risk.iloc[i], returns_mean.iloc[i], risk.index[i])

plt.xlabel("Risk")
plt.ylabel("Return")
plt.title("Risk vs Return")
plt.grid()
plt.show(block=True)

stock1 = returns["RELIANCE.NS"]
stock2 = returns["TCS.NS"]

t_stat, p_value = ttest_ind(stock1, stock2, equal_var=False)

print("\n--- T-TEST RESULT ---")
print("T-Statistic:", t_stat)
print("P-Value:", p_value)

if p_value < 0.05:
    print("Conclusion: Significant difference in returns")
else:
    print("Conclusion: No significant difference in returns")