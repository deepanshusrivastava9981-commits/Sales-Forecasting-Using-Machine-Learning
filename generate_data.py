import os
import numpy as np
import pandas as pd

os.makedirs("data", exist_ok=True)

np.random.seed(42)

# Generate approximately 3 years of daily sales
dates = pd.date_range(
    end=pd.Timestamp.today().normalize(),
    periods=1095,
    freq="D"
)

data = pd.DataFrame({"Date": dates})

# Sales patterns
trend = np.arange(len(data)) * 2.5
weekly = 150 * np.sin(
    2 * np.pi * data["Date"].dt.day_of_week / 7
)
yearly = 350 * np.sin(
    2 * np.pi * data["Date"].dt.day_of_year / 365.25
)
monthly = 100 * np.sin(
    2 * np.pi * data["Date"].dt.day / 30
)

noise = np.random.normal(0, 120, len(data))

data["Sales"] = (
    2500 + trend + weekly + yearly + monthly + noise
).clip(lower=500).round(2)
data.to_csv("data/sales_data.csv", index=False)

print("Dataset generated successfully!")
print(data.head())
print("Total records:", len(data))