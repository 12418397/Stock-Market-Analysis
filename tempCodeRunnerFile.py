import yfinance as yf
import pandas as pd

# Download 5 years of NIFTY 50 data
data = yf.download("^NSEI", start="2019-01-01", end="2024-01-01")

# Show first 5 rows to understand structure
print(data.head())

# Show overall info (columns, data types, null values)
print(data.info())

# Check missing values in each column
print(data.isnull().sum())

# Check duplicate rows
print(data.duplicated().sum())