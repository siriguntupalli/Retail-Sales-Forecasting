import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter
from io import BytesIO
from sklearn.ensemble import IsolationForest
import pmdarima as pm


st.set_page_config(page_title="Sales Forecast & Anomalies", layout="wide")

# --- Helpers ---------------------------------------------------------------
@st.cache_data
def load_data(path="sales_history.csv"):
    df = pd.read_csv(path)
    df['date'] = pd.to_datetime(df['date'])
    # compute revenue
    df['revenue'] = df['units_sold'] * df['unit_price']
    return df

@st.cache_data
def aggregate_monthly(df):
    df_m = (
        df
        .assign(year_month=lambda d: d['date'].dt.to_period('M').dt.to_timestamp())
        .groupby(['year_month','region','product'], as_index=False)
        ['revenue'].sum()
        .rename(columns={'year_month':'ds','revenue':'y'})
    )
    return df_m

def get_filtered_series(df_monthly, region, product):
    sel = df_monthly.copy()
    if region != 'All':
        sel = sel[sel['region'] == region]
    if product != 'All':
        sel = sel[sel['product'] == product]
    series = (
        sel.groupby('ds', as_index=True)['y']
        .sum()
        .asfreq('MS')
    )
    series = series.fillna(0)
    return series

@st.cache_data
def auto_arima_forecast(series, months_ahead=6):
    import warnings
    warnings.filterwarnings("ignore")
    if len(series) < 12:
        last = series.iloc[-1] if len(series) > 0 else 0
        idx = pd.date_range(start=series.index[-1] + pd.offsets.MonthBegin(1), periods=months_ahead, freq='MS')
        vals = [last]*months_ahead
        return pd.Series(vals, index=idx), None, 'naive'

    try:
        model = pm.auto_arima(series, seasonal=True, m=12, suppress_warnings=True, error_action='ignore')
        fc, confint = model.predict(n_periods=months_ahead, return_conf_int=True, alpha=0.2)
        idx = pd.date_range(start=series.index[-1] + pd.offsets.MonthBegin(1), periods=months_ahead, freq='MS')
        fc_series = pd.Series(fc, index=idx)
        conf_df = pd.DataFrame(confint, index=idx, columns=['lower','upper'])
        return fc_series, conf_df, 'arima'
    except:
        last_val = float(series.iloc[-1])
        idx = pd.date_range(start=series.index[-1] + pd.offsets.MonthBegin(1), periods=months_ahead, freq='MS')
        fc_series = pd.Series([last_val]*months_ahead, index=idx)
        return fc_series, None, 'naive'

@st.cache_data
def detect_anomalies(series, n_lags=3, contamination=0.03):
    df = pd.DataFrame({'y':series})
    for i in range(1, n_lags+1):
        df[f'lag_{i}'] = df['y'].shift(i)
    df['rolling_mean_3'] = df['y'].rolling(3).mean()
    df = df.dropna()
    if df.shape[0] < 5:
        df['anomaly'] = False
        df['anomaly_score'] = 0.0
        return df
    from sklearn.preprocessing import StandardScaler
    X = df.drop(columns=['y']).values
    X = StandardScaler().fit_transform(X)
    iso = IsolationForest(contamination=contamination, random_state=42)
    preds = iso.fit_predict(X)
    scores = iso.decision_function(X)
    df['anomaly'] = preds == -1
    df['anomaly_score'] = -scores
    return df

def to_csv_bytes(df):
    b = BytesIO()
    df.to_csv(b, index=True)
    b.seek(0)
    return b

# --- App layout ------------------------------------------------------------
st.title("Retail Sales Forecasting & Anomaly Detection")
# st.markdown("Upload a CSV or use the default sales_history.csv. The app aggregates monthly revenue and provides forecasts and anomaly flags.")
st.markdown("""
Sales forecasting applies statistical and machine learning models to time-series data.  
It captures trends, seasonality, and demand patterns.  
The forecasts enable data-driven strategic planning.
""")
st.markdown(
    "Team: Hiveminds  \n"
    "Ch.S.L.S. Harshini (22JR1A0512)  \n"
    "G.N.V. Tejaswini (22JR1A0522)  \n"
    "G. Siri Gayatri Mani (22JR1A0525)  \n"
    "K. Meghana (22JR1A0529)  \n"
    "K. Joshna (22JR1A0531)"
)

# Sidebar
st.sidebar.header("Data & Options")
use_uploaded = st.sidebar.checkbox("Upload my CSV file", value=False)
if use_uploaded:
    uploaded_file = st.sidebar.file_uploader("Upload sales CSV", type=['csv'])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        df['date'] = pd.to_datetime(df['date'])
        df['revenue'] = df['units_sold'] * df['unit_price']
    else:
        st.sidebar.info("No file uploaded: using default file on server")
        df = load_data()
else:
    df = load_data()

months_ahead = st.sidebar.number_input("Forecast horizon (months)", min_value=1, max_value=12, value=6)
contamination = st.sidebar.slider("Anomaly contamination (fraction)", min_value=0.0, max_value=0.2, value=0.03, step=0.01)

# Aggregate monthly
df_monthly = aggregate_monthly(df)

# Filters
regions = ['All'] + sorted(df['region'].unique().tolist())
products = ['All'] + sorted(df['product'].unique().tolist())
selected_region = st.sidebar.selectbox("Region", regions)
selected_product = st.sidebar.selectbox("Product", products)

# Main selected series
series = get_filtered_series(df_monthly, selected_region, selected_product)

st.subheader("Selected Series: Monthly Revenue")
st.line_chart(series.rename('revenue'))
st.write("Data points: {} | Range: {} to {}".format(len(series), series.index.min().date(), series.index.max().date()))

# Forecasting main
st.header("Forecast - Selected Series")
fc_series, conf_df, model_name = auto_arima_forecast(series, months_ahead=months_ahead)
fig, ax = plt.subplots(figsize=(10,4))
ax.plot(series.index, series.values, label='history')
ax.plot(fc_series.index, fc_series.values, label='forecast', linestyle='--')
if conf_df is not None:
    ax.fill_between(conf_df.index.to_pydatetime(), conf_df['lower'], conf_df['upper'], alpha=0.2, label='80% CI')
ax.set_title(f'Forecast ({model_name}) - next {months_ahead} months')
ax.legend()
ax.xaxis.set_major_formatter(DateFormatter("%Y-%m"))
plt.xticks(rotation=45)
st.pyplot(fig)

# Anomaly detection
st.header("Anomalies - Selected Series")
an_df = detect_anomalies(series, n_lags=3, contamination=contamination)
anomalies = an_df[an_df['anomaly']]
if len(anomalies) > 0:
    st.dataframe(anomalies.reset_index()[['ds','y','anomaly_score']])
    fig2, ax2 = plt.subplots(figsize=(10,3))
    ax2.plot(series.index, series.values, label='history')
    ax2.scatter(anomalies.index, anomalies['y'], color='red', label='anomaly')
    ax2.legend()
    st.pyplot(fig2)
else:
    st.write("No anomalies detected.")

# --- Product-level dashboards ---------------------------------------------
st.header("Top-N Product Dashboards")
N = st.sidebar.slider("Top N products by total revenue", 1, 10, 3)

# Compute total revenue per product
top_products = df.groupby('product')['revenue'].sum().sort_values(ascending=False).head(N).index.tolist()

for prod in top_products:
    st.subheader(f"Product: {prod}")
    s = get_filtered_series(df_monthly, selected_region, prod)
    # forecast
    fc, conf, model = auto_arima_forecast(s, months_ahead=months_ahead)
    figp, axp = plt.subplots(figsize=(8,3))
    axp.plot(s.index, s.values, label='history')
    axp.plot(fc.index, fc.values, linestyle='--', label='forecast')
    if conf is not None:
        axp.fill_between(conf.index.to_pydatetime(), conf['lower'], conf['upper'], alpha=0.2)
    axp.set_title(f"{prod} - Forecast ({model})")
    axp.legend()
    st.pyplot(figp)
    # anomalies
    adf = detect_anomalies(s, n_lags=3, contamination=contamination)
    anoms = adf[adf['anomaly']]
    if len(anoms) > 0:
        figap, axap = plt.subplots(figsize=(8,2))
        axap.plot(s.index, s.values, label='history')
        axap.scatter(anoms.index, anoms['y'], color='red', label='anomaly')
        axap.set_title(f"{prod} - Anomalies")
        axap.legend()
        st.pyplot(figap)
# --- Future Restock/Overstock Suggestions ---------------------------------
# --- Past Data Based Buying Suggestions -----------------------------------
st.header("📊 Past Data Based Buying Suggestions")

buy_suggestions = []
for prod in df['product'].unique():
    s = get_filtered_series(df_monthly, selected_region, prod)
    if len(s) < 3:
        continue
    
    # Detect anomalies
    adf = detect_anomalies(s, n_lags=3, contamination=contamination)
    if len(adf) == 0:
        continue
    
    mean_sales = s.mean()
    
    # Restock = anomaly below average
    restock = adf[(adf['anomaly']) & (adf['y'] < mean_sales)]
    for idx, row in restock.iterrows():
        buy_suggestions.append({
            "Product": prod,
            "Month": idx.strftime("%Y-%m"),
            "Sales": round(row['y'], 2),
            "Recommendation": "Restock"
        })
    
    # Avoid Overstock = anomaly above average
    overstock = adf[(adf['anomaly']) & (adf['y'] > mean_sales)]
    for idx, row in overstock.iterrows():
        buy_suggestions.append({
            "Product": prod,
            "Month": idx.strftime("%Y-%m"),
            "Sales": round(row['y'], 2),
            "Recommendation": "Avoid Overstock"
        })

if buy_suggestions:
    buy_df = pd.DataFrame(buy_suggestions)
    st.dataframe(buy_df)
    csv_bytes = to_csv_bytes(buy_df)
    st.download_button("Download Past Buying Suggestions CSV",
                       data=csv_bytes,
                       file_name="past_buying_suggestions.csv",
                       mime="text/csv")
else:
    st.info("No buying suggestions found based on past anomalies.")