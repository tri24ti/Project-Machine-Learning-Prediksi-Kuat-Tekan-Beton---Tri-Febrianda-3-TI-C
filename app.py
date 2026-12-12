import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

st.set_page_config(
    page_title="Prediksi Kuat Tekan Beton",
    page_icon="🏗️",
    layout="wide"
)

st.title("🏗️ Prediksi Kuat Tekan Beton")
st.write(
    "Aplikasi ini membandingkan model Linear Regression dan Random Forest Regressor "
    "untuk memprediksi kuat tekan beton berdasarkan komposisi bahan dan umur beton."
)

@st.cache_resource
def train_models():
    data_path = "Concrete_Data.xlsx"
    df = pd.read_excel(data_path)

    # Mengikuti preprocessing pada notebook project:
    # menghapus data duplikat dan menangani missing value numerik dengan median.
    df = df.drop_duplicates().copy()
    numeric_cols = df.select_dtypes(include=np.number).columns
    for col in numeric_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    target_matches = [c for c in df.columns if "strength" in c.lower()]
    if not target_matches:
        raise ValueError("Kolom target kuat tekan beton tidak ditemukan.")

    target_col = target_matches[0]
    X = df.drop(columns=[target_col]).copy()
    y = df[target_col].copy()

    X = X.apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(y, errors="coerce")
    valid = X.notna().all(axis=1) & y.notna()
    X, y = X.loc[valid].copy(), y.loc[valid].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    scaler_eval = StandardScaler()
    X_train_scaled = scaler_eval.fit_transform(X_train)
    X_test_scaled = scaler_eval.transform(X_test)

    lr_eval = LinearRegression()
    lr_eval.fit(X_train_scaled, y_train)
    pred_lr = lr_eval.predict(X_test_scaled)

    rf_eval = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_eval.fit(X_train, y_train)
    pred_rf = rf_eval.predict(X_test)

    metrics = pd.DataFrame({
        "Model": ["Linear Regression", "Random Forest Regressor"],
        "RMSE": [
            np.sqrt(mean_squared_error(y_test, pred_lr)),
            np.sqrt(mean_squared_error(y_test, pred_rf))
        ],
        "MAE": [
            mean_absolute_error(y_test, pred_lr),
            mean_absolute_error(y_test, pred_rf)
        ],
        "R²": [
            r2_score(y_test, pred_lr),
            r2_score(y_test, pred_rf)
        ]
    })

    # Model final dilatih ulang dengan seluruh data bersih untuk prediksi input pengguna.
    scaler_final = StandardScaler()
    X_scaled = scaler_final.fit_transform(X)

    lr_final = LinearRegression()
    lr_final.fit(X_scaled, y)

    rf_final = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_final.fit(X, y)

    importance = pd.DataFrame({
        "Atribut": X.columns,
        "Importance": rf_final.feature_importances_
    }).sort_values("Importance", ascending=False)

    return X, y, metrics, scaler_final, lr_final, rf_final, importance, len(df), len(X_train), len(X_test)

try:
    X, y, metrics, scaler, lr_model, rf_model, importance, n_data, n_train, n_test = train_models()
except Exception as e:
    st.error(f"Model gagal disiapkan: {e}")
    st.stop()

st.subheader("Ringkasan Dataset")
c1, c2, c3 = st.columns(3)
c1.metric("Data setelah cleaning", f"{n_data:,}")
c2.metric("Data latih (80%)", f"{n_train:,}")
c3.metric("Data uji (20%)", f"{n_test:,}")

st.subheader("Perbandingan Kinerja Model")
st.caption("Metrik dihitung pada data uji dengan pembagian 80:20 dan random_state=42.")
st.dataframe(metrics.round(4), use_container_width=True, hide_index=True)

best_model = metrics.sort_values("RMSE").iloc[0]["Model"]
st.info(f"Berdasarkan RMSE pada data uji, model dengan hasil terbaik adalah **{best_model}**.")

st.divider()
st.subheader("Prediksi Kuat Tekan Beton")
st.write("Masukkan komposisi bahan beton dan umur beton. Satuan komposisi mengikuti dataset, yaitu kg/m³.")

# Names follow the dataset columns exactly.
input_values = {}
labels = {
    X.columns[0]: ("Cement", 0.0, 540.0, 1.0, 250.0),
    X.columns[1]: ("Blast Furnace Slag", 0.0, 359.4, 1.0, 100.0),
    X.columns[2]: ("Fly Ash", 0.0, 200.1, 1.0, 50.0),
    X.columns[3]: ("Water", 121.8, 247.0, 1.0, 180.0),
    X.columns[4]: ("Superplasticizer", 0.0, 32.2, 0.1, 5.0),
    X.columns[5]: ("Coarse Aggregate", 801.0, 1145.0, 1.0, 950.0),
    X.columns[6]: ("Fine Aggregate", 594.0, 992.6, 1.0, 750.0),
    X.columns[7]: ("Age (day)", 1.0, 365.0, 1.0, 28.0),
}

with st.form("prediction_form"):
    col_a, col_b = st.columns(2)
    for idx, col in enumerate(X.columns):
        label, minimum, maximum, step, default = labels[col]
        target_col = col_a if idx % 2 == 0 else col_b
        input_values[col] = target_col.number_input(
            label,
            min_value=float(minimum),
            max_value=float(maximum),
            value=float(default),
            step=float(step),
            help=f"Rentang dataset: {X[col].min():.2f} sampai {X[col].max():.2f}"
        )
    submitted = st.form_submit_button("Prediksi Kuat Tekan Beton", type="primary", use_container_width=True)

if submitted:
    input_df = pd.DataFrame([input_values], columns=X.columns)
    pred_lr = float(lr_model.predict(scaler.transform(input_df))[0])
    pred_rf = float(rf_model.predict(input_df)[0])

    st.subheader("Hasil Prediksi")
    r1, r2 = st.columns(2)
    r1.metric("Linear Regression", f"{pred_lr:.2f} MPa")
    r2.metric("Random Forest Regressor", f"{pred_rf:.2f} MPa")

    st.caption(
        "Nilai prediksi merupakan estimasi berdasarkan pola pada dataset, "
        "bukan pengganti pengujian kuat tekan beton di laboratorium."
    )

st.divider()
st.subheader("Feature Importance – Random Forest")
fig, ax = plt.subplots(figsize=(9, 5))
plot_data = importance.sort_values("Importance", ascending=True)
ax.barh(plot_data["Atribut"], plot_data["Importance"])
ax.set_xlabel("Tingkat Kepentingan")
ax.set_ylabel("Atribut")
ax.set_title("Feature Importance Random Forest Regressor")
fig.tight_layout()
st.pyplot(fig)
st.dataframe(importance.round(6), use_container_width=True, hide_index=True)

with st.expander("Tentang aplikasi dan batasan"):
    st.write(
        "Aplikasi menggunakan dataset Concrete Compressive Strength. "
        "Data duplikat dihapus, missing value numerik diisi dengan median, "
        "dan data dibagi menjadi 80% data latih serta 20% data uji untuk evaluasi. "
        "Linear Regression menggunakan StandardScaler, sedangkan Random Forest "
        "menggunakan fitur pada skala aslinya. Untuk prediksi interaktif, kedua model "
        "dilatih ulang menggunakan seluruh data bersih."
    )
