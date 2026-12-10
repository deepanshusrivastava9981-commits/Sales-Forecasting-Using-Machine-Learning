import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Page Configuration
st.set_page_config(
    page_title="Sales Forecasting System",
    page_icon="📊",
    layout="wide"
)

# Premium Dark Theme
st.markdown("""
<style>
.stApp {
    background-color: #0E1117;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #161B22;
}

[data-testid="stMetric"] {
    background-color: #1C2635;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #303D50;
}

h1, h2, h3 {
    color: #58A6FF;
}

.stButton button {
    background-color: #238636;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
}

.stButton button:hover {
    background-color: #2EA043;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# Load Dataset
@st.cache_data
def load_data():
    df = pd.read_csv("data/sales_data.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df


# Load ML Model
@st.cache_resource
def load_model():
    model = joblib.load("models/sales_model.pkl")
    features = joblib.load("models/features.pkl")
    return model, features


data = load_data()
model, features = load_model()


# Dashboard Header
st.title("📊 Sales Forecasting Dashboard")

st.subheader(
    "Machine Learning Based Sales Prediction System"
)

st.write(
    "Analyze historical sales data and predict future sales "
    "using Machine Learning."
)

st.divider()


# Sidebar
st.sidebar.title("Dashboard Menu")
st.sidebar.write("Sales Forecasting System")

forecast_days = st.sidebar.selectbox(
    "Select Forecast Days",
    [30, 60, 90]
)


# KPI Metrics
total_sales = data["Sales"].sum()
average_sales = data["Sales"].mean()
max_sales = data["Sales"].max()
min_sales = data["Sales"].min()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Sales", f"₹{total_sales:,.2f}")
col2.metric("Average Sales", f"₹{average_sales:,.2f}")
col3.metric("Highest Sales", f"₹{max_sales:,.2f}")
col4.metric("Lowest Sales", f"₹{min_sales:,.2f}")

st.divider()


# Daily Sales Analysis
st.header("📈 Daily Sales Analysis")

daily_fig = px.line(
    data,
    x="Date",
    y="Sales",
    title="Daily Sales Trend",
    template="plotly_dark"
)

st.plotly_chart(daily_fig, use_container_width=True)


# Monthly Sales Analysis
st.header("📅 Monthly Sales Analysis")

monthly_data = (
    data.set_index("Date")["Sales"]
    .resample("ME")
    .sum()
    .reset_index()
)

monthly_fig = px.bar(
    monthly_data,
    x="Date",
    y="Sales",
    title="Monthly Sales Revenue",
    template="plotly_dark"
)

st.plotly_chart(monthly_fig, use_container_width=True)


# Forecast Feature Engineering
def make_features(history, date):
    return {
        "day": date.day,
        "month": date.month,
        "year": date.year,
        "day_of_week": date.day_of_week,
        "day_of_year": date.dayofyear,
        "lag_1": history.iloc[-1],
        "lag_7": history.iloc[-7],
        "lag_30": history.iloc[-30],
        "rolling_mean_7": history.iloc[-7:].mean(),
        "rolling_mean_30": history.iloc[-30:].mean()
    }


# Future Sales Forecast
st.divider()

st.header("🔮 Future Sales Forecast")

if st.button("Generate Sales Forecast", type="primary"):

    history = pd.Series(
        data["Sales"].astype(float).tolist()
    )

    future_dates = pd.date_range(
        start=data["Date"].max() + pd.Timedelta(days=1),
        periods=forecast_days,
        freq="D"
    )

    forecast_predictions = []

    for date in future_dates:

        feature_values = make_features(history, date)

        input_data = pd.DataFrame(
            [feature_values]
        )[features]

        prediction = model.predict(input_data)[0]
        prediction = max(0, prediction)

        forecast_predictions.append(prediction)

        history = pd.concat(
            [history, pd.Series([prediction])],
            ignore_index=True
        )

    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Predicted Sales": forecast_predictions
    })

    st.success("Sales Forecast Generated Successfully!")

    forecast_total = forecast_df["Predicted Sales"].sum()
    forecast_average = forecast_df["Predicted Sales"].mean()

    c1, c2 = st.columns(2)

    c1.metric(
        "Total Forecasted Sales",
        f"₹{forecast_total:,.2f}"
    )

    c2.metric(
        "Average Predicted Sales",
        f"₹{forecast_average:,.2f}"
    )

    # Forecast Graph
    forecast_fig = px.line(
        forecast_df,
        x="Date",
        y="Predicted Sales",
        title="Future Sales Prediction",
        markers=True,
        template="plotly_dark"
    )

    st.plotly_chart(
        forecast_fig,
        use_container_width=True
    )

    # Forecast Table
    st.subheader("Forecast Data")

    st.dataframe(
        forecast_df,
        use_container_width=True
    )

    # Download CSV
    csv = forecast_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Forecast CSV",
        data=csv,
        file_name="sales_forecast.csv",
        mime="text/csv"
    )


# Model Performance Evaluation
st.divider()

st.header("🤖 Model Performance Evaluation")

evaluation_data = data.copy()

evaluation_data["day"] = evaluation_data["Date"].dt.day
evaluation_data["month"] = evaluation_data["Date"].dt.month
evaluation_data["year"] = evaluation_data["Date"].dt.year
evaluation_data["day_of_week"] = (
    evaluation_data["Date"].dt.day_of_week
)
evaluation_data["day_of_year"] = (
    evaluation_data["Date"].dt.day_of_year
)

evaluation_data["lag_1"] = (
    evaluation_data["Sales"].shift(1)
)

evaluation_data["lag_7"] = (
    evaluation_data["Sales"].shift(7)
)

evaluation_data["lag_30"] = (
    evaluation_data["Sales"].shift(30)
)

evaluation_data["rolling_mean_7"] = (
    evaluation_data["Sales"].shift(1).rolling(7).mean()
)

evaluation_data["rolling_mean_30"] = (
    evaluation_data["Sales"].shift(1).rolling(30).mean()
)

evaluation_data = evaluation_data.dropna()

X = evaluation_data[features]
y = evaluation_data["Sales"]

split = int(len(evaluation_data) * 0.8)

X_test = X.iloc[split:]
y_test = y.iloc[split:]

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

m1, m2, m3 = st.columns(3)

m1.metric("MAE", f"{mae:.2f}")
m2.metric("RMSE", f"{rmse:.2f}")
m3.metric("R² Score", f"{r2:.4f}")


# Actual vs Predicted Sales Graph
st.subheader("Actual vs Predicted Sales")

comparison = pd.DataFrame({
    "Actual Sales": y_test.values,
    "Predicted Sales": predictions,
    "Date": evaluation_data["Date"].iloc[split:].values
})

comparison_fig = px.line(
    comparison,
    x="Date",
    y=["Actual Sales", "Predicted Sales"],
    title="Actual vs Predicted Sales Comparison",
    template="plotly_dark"
)

st.plotly_chart(
    comparison_fig,
    use_container_width=True
)


# Footer
st.divider()

st.caption(
    "Sales Forecasting Using Machine Learning | "
    "Python | Pandas | Scikit-learn | Streamlit"
)