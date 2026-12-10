import os
import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

os.makedirs("models", exist_ok=True)

# Load dataset
data = pd.read_csv("data/sales_data.csv")
data["Date"] = pd.to_datetime(data["Date"])

# Feature engineering
def create_features(df):
    df = df.copy()

    df["day"] = df["Date"].dt.day
    df["month"] = df["Date"].dt.month
    df["year"] = df["Date"].dt.year
    df["day_of_week"] = df["Date"].dt.day_of_week
    df["day_of_year"] = df["Date"].dt.day_of_year

    df["lag_1"] = df["Sales"].shift(1)
    df["lag_7"] = df["Sales"].shift(7)
    df["lag_30"] = df["Sales"].shift(30)

    df["rolling_mean_7"] = df["Sales"].shift(1).rolling(7).mean()
    df["rolling_mean_30"] = df["Sales"].shift(1).rolling(30).mean()

    return df.dropna()

data = create_features(data)

features = [
    "day", "month", "year", "day_of_week",
    "day_of_year", "lag_1", "lag_7", "lag_30",
    "rolling_mean_7", "rolling_mean_30"
]

X = data[features]
y = data["Sales"]

# Chronological train-test split
split = int(len(data) * 0.8)

X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# Models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, random_state=42
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100, random_state=42
    )
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    results[name] = {
        "model": model,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }

    print(f"\n{name}")
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

# Select best model based on MAE
best_name = min(results, key=lambda name: results[name]["MAE"])
best_model = results[best_name]["model"]

joblib.dump(best_model, "models/sales_model.pkl")
joblib.dump(features, "models/features.pkl")

print("\nBest Model:", best_name)
print("Model saved successfully!")