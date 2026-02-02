# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter
from io import BytesIO
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import warnings
from datetime import datetime

st.set_page_config(page_title="Sales Forecast & Anomalies", layout="wide")
warnings.filterwarnings("ignore")

# ---------- CONFIG ----------
DEFAULT_HORIZON = 6
ANOMALY_CONTAM = 0.03
# possible paths to check for your CSV (order matters)
CSV_CANDIDATES = [
    "/mnt/data/sales_history.csv",
    "./sales_history.csv",
    "./data/sales_history.csv",
    "data/sales_history.csv"
]

# ---------- HELPERS ----------
def find_csv_path():
    for p in CSV_CANDIDATES:
        try:
            with open(p, "r"):
                return p
        except Exception:
            continue
    return None

@st.cache_data
def load_data_from_path(path):
    df = pd.read_csv(path)
    # Normalize columns if necessary
    df.columns = [c.strip() for c in df.columns]
    # parse date
    df['date'] = pd.to_datetime(df['date'])
    # revenue
    if 'revenue' not in df.columns:
        if 'units_sold' in df.columns and 'unit_price' in df.columns:
            df['revenue'] = df['units_sold'] * df['unit_price']
        else:
            # if revenue not available and units/price missing, try 'sales' column
            if 'sales' in df.columns:
                df['revenue'] = df['sales']
            else:
                raise ValueError("No revenue or units_sold+unit_price found in CSV")
    return df

@st.cache_data
def aggregate_monthly(df):
    df_m = (
        df.assign(year_month=lambda d: d['date'].dt.to_period('M').dt.to_timestamp())
          .groupby(['year_month','region','product'], as_index=False)['revenue'].sum()
          .rename(columns={'year_month':'ds','revenue':'y'})
    )
    return df_m

def series_from_filters(df_monthly, region="All", product="All"):
    sel = df_monthly.copy()
    if region != "All":
        sel = sel[sel['region'] == region]
    if product != "All":
        sel = sel[sel['product'] == product]
    s = sel.groupby('ds', as_index=True)['y'].sum().asfreq('MS')
    s = s.fillna(0)
    return s

def safe_auto_arima_forecast(series, months_ahead=6):
    """
    Try pmdarima.auto_arima. If unavailable or fails, fallback to simple seasonal-naive.
    Returns: (fc_series, conf_df_or_None, model_name)
    """
    try:
        import pmdarima as pm
        if len(series.dropna()) < 8:
            raise ValueError("too short")
        model = pm.auto_arima(series, seasonal=True, m=12, suppress_warnings=True, error_action='ignore')
        fc, confint = model.predict(n_periods=months_ahead, return_conf_int=True, alpha=0.2)
        idx = pd.date_range(start=series.index[-1] + pd.offsets.MonthBegin(1), periods=months_ahead, freq='MS')
        return pd.Series(fc, index=idx), pd.DataFrame(confint, index=idx, columns=['lower','upper']), 'auto_arima'
    except Exception:
        # seasonal naive fallback (use same month last year if available, otherwise last value)
        last_idx = series.index
        if len(last_idx) == 0:
            idx = pd.date_range(start=pd.Timestamp(datetime.now()).to_period('M').to_timestamp(), periods=months_ahead, freq='MS')
            vals = [0]*months_ahead
            return pd.Series(vals, index=idx), None, 'naive'
        idx = pd.date_range(start=series.index[-1] + pd.offsets.MonthBegin(1), periods=months_ahead, freq='MS')
        vals = []
        for dt in idx:
            ref = dt - pd.DateOffset(years=1)
            if ref in series.index:
                vals.append(series.loc[ref])
            else:
                vals.append(series.iloc[-1])
        return pd.Series(vals, index=idx), None, 'seasonal_naive'

def detect_anomalies(series, n_lags=3, contamination=ANOMALY_CONTAM):
    df = pd.DataFrame({'y': series})
    for i in range(1, n_lags+1):
        df[f'lag_{i}'] = df['y'].shift(i)
    df['rolling_mean_3'] = df['y'].rolling(3).mean()
    df = df.dropna()
    if df.shape[0] < 5:
        df['anomaly'] = False
        df['anomaly_score'] = 0.0
        return df
    X = df.drop(columns=['y']).values
    X = StandardScaler().fit_transform(X)
    iso = IsolationForest(contamination=contamination, random_state=42)
    preds = iso.fit_predict(X)
    scores = iso.decision_function(X)
    df['anomaly'] = preds == -1
    df['anomaly_score'] = -scores
    return df

def df_to_csv_bytes(df):
    b = BytesIO()
    df.to_csv(b)
    b.seek(0)
    return b

# ---------- APP UI ----------
st.title("Sales Forecasting & Anomaly Detection")
st.markdown("This app loads the provided sales_history.csv, aggregates monthly revenue, forecasts the next 6 months and detects anomalies automatically. No upload required.")

# find CSV
csv_path = find_csv_path()
if csv_path is None:
    st.error("Could not find sales_history.csv in expected locations. Please place the file at one of: " + ", ".join(CSV_CANDIDATES))
    st.stop()

# controls
horizon = st.sidebar.number_input("Forecast horizon (months)", min_value=1, max_value=12, value=DEFAULT_HORIZON)
contamination = st.sidebar.slider("Anomaly contamination (fraction)", 0.0, 0.2, ANOMALY_CONTAM, 0.01)
topN = st.sidebar.slider("Top N products dashboards", 1, 10, 3)

# load & preprocess
df = load_data_from_path(csv_path)
df_monthly = aggregate_monthly(df)

# filters in UI
regions = ['All'] + sorted(df['region'].unique().tolist()) if 'region' in df.columns else ['All']
products = ['All'] + sorted(df['product'].unique().tolist()) if 'product' in df.columns else ['All']
selected_region = st.sidebar.selectbox("Region", regions)
selected_product = st.sidebar.selectbox("Product", products)

# selected series
series = series_from_filters(df_monthly, selected_region, selected_product)
st.subheader("Selected Series (Monthly Revenue)")
st.line_chart(series.rename('revenue'))
st.write(f"Data points: {len(series)} | Range: {series.index.min().date()} to {series.index.max().date()}")

# forecasting for selected series
st.header("Forecast (Selected Series)")
fc_series, conf_df, model_name = safe_auto_arima_forecast(series, months_ahead=horizon)

# plot forecast
fig, ax = plt.subplots(figsize=(10,4))
ax.plot(series.index, series.values, label='history')
ax.plot(fc_series.index, fc_series.values, label='forecast', linestyle='--')
if conf_df is not None:
    ax.fill_between(conf_df.index.to_pydatetime(), conf_df['lower'], conf_df['upper'], alpha=0.2, label='80% CI')
ax.set_title(f'Forecast ({model_name}) - next {horizon} months')
ax.set_xlabel('Month')
ax.set_ylabel('Revenue')
ax.legend()
ax.xaxis.set_major_formatter(DateFormatter("%Y-%m"))
plt.xticks(rotation=45)
st.pyplot(fig)

# anomaly detection for selected series
st.header("Anomalies (Selected Series)")
an_df = detect_anomalies(series, n_lags=3, contamination=contamination)
if an_df is not None and 'anomaly' in an_df.columns:
    anomalies = an_df[an_df['anomaly']].copy()
    if len(anomalies) > 0:
        an_table = anomalies.reset_index().rename(columns={'index':'month'})[['month','y','anomaly_score']]
        an_table['month'] = an_table['month'].dt.to_period('M').astype(str)
        st.write(f"Detected {len(an_table)} anomalies")
        st.dataframe(an_table)
        fig2, ax2 = plt.subplots(figsize=(10,3))
        ax2.plot(series.index, series.values, label='history')
        ax2.scatter(anomalies.index, anomalies['y'], c='red', label='anomaly')
        ax2.set_title('Anomalies (historical)')
        ax2.set_xlabel('Month')
        ax2.set_ylabel('Revenue')
        ax2.legend()
        ax2.xaxis.set_major_formatter(DateFormatter("%Y-%m"))
        plt.xticks(rotation=45)
        st.pyplot(fig2)
    else:
        st.write("No anomalies detected for the selected series.")
else:
    st.write("Not enough data to run anomaly detection for the selected series.")

# export selected forecast & anomalies
export_fc = pd.DataFrame({'ds': fc_series.index, 'forecast': fc_series.values})
if conf_df is not None:
    export_fc['lower_80'] = conf_df['lower'].values
    export_fc['upper_80'] = conf_df['upper'].values
st.download_button("Download forecast.csv (selected)", data=df_to_csv_bytes(export_fc), file_name="forecast.csv", mime="text/csv")

if an_df is not None and 'anomaly' in an_df.columns:
    export_an = an_df.reset_index().rename(columns={'index':'ds'})[['ds','y','anomaly_score','anomaly']]
    st.download_button("Download anomalies.csv (selected)", data=df_to_csv_bytes(export_an), file_name="anomalies.csv", mime="text/csv")

# --- Top-N product dashboards ---
st.header(f"Top-{topN} Product Dashboards (by total revenue)")
top_products = df.groupby('product')['revenue'].sum().sort_values(ascending=False).head(topN).index.tolist()
for prod in top_products:
    st.subheader(f"Product: {prod}")
    s_prod = series_from_filters(df_monthly, selected_region, prod)
    fc_p, conf_p, mname_p = safe_auto_arima_forecast(s_prod, months_ahead=horizon)
    figp, axp = plt.subplots(figsize=(9,3))
    axp.plot(s_prod.index, s_prod.values, label='history')
    axp.plot(fc_p.index, fc_p.values, linestyle='--', label='forecast')
    if conf_p is not None:
        axp.fill_between(conf_p.index.to_pydatetime(), conf_p['lower'], conf_p['upper'], alpha=0.2)
    axp.set_title(f"{prod} - Forecast ({mname_p})")
    axp.legend()
    axp.xaxis.set_major_formatter(DateFormatter("%Y-%m"))
    plt.xticks(rotation=45)
    st.pyplot(figp)

    # anomalies for product
    adf = detect_anomalies(s_prod, n_lags=3, contamination=contamination)
    anoms = adf[adf['anomaly']]
    if len(anoms) > 0:
        figap, axap = plt.subplots(figsize=(9,2))
        axap.plot(s_prod.index, s_prod.values, label='history')
        axap.scatter(anoms.index, anoms['y'], c='red', label='anomaly')
        axap.set_title(f"{prod} - Anomalies")
        axap.legend()
        axap.xaxis.set_major_formatter(DateFormatter("%Y-%m"))
        plt.xticks(rotation=45)
        st.pyplot(figap)

st.markdown("---")
st.markdown("App automatically loads the provided sales_history.csv (no upload required). To run locally: pip install -r requirements.txt and streamlit run app.py.")