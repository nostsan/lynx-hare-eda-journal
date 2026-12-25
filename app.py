"""Aplikasi TA-12 - Rian Surya (301240058). Jalankan: streamlit run app.py"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

raw = pd.read_csv(Path(__file__).parent / "data" / "pelt.csv")
df = raw[["Year", "Hare", "Lynx"]].copy()
df.index = pd.to_datetime(df.pop("Year").astype(str), format="%Y")

st.title("EDA Time Series: Lynx vs Snowshoe Hare (1845-1935)")
st.caption("Rian Surya | 301240058 | Kelas 5C")
st.line_chart(df)

kol = st.selectbox("Variabel", ["Hare", "Lynx"])
periode = st.slider("Periode dekomposisi (tahun)", 8, 12, 10)
jendela = st.slider("Jendela rolling (tahun)", 3, 20, 10)

st.subheader("Dekomposisi")
fig = seasonal_decompose(df[kol], period=periode).plot()
fig.set_size_inches(10, 8)
st.pyplot(fig)
plt.close(fig)

st.subheader("Rolling mean dan rolling std")
st.line_chart(pd.DataFrame({
    "Asli": df[kol],
    "Rolling mean": df[kol].rolling(jendela).mean(),
    "Rolling std": df[kol].rolling(jendela).std(),
}))

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
p = adfuller(df[kol], autolag="AIC")[1]
st.metric("p-value ADF", f"{p:.2e}")
st.write("Stasioner menurut ADF" if p < 0.05 else "Belum stasioner menurut ADF")
