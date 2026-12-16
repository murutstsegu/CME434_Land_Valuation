import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium
import joblib
import os
import datetime
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb

# ---------------- HEADER ----------------
st.set_page_config(page_title="CME434 Land Valuation", layout="wide")

PROJECT_TITLE = "A GIS and ML-Based Land Parcel Valuation System for Decision Support"
STUDENTS = [
    ("Yusuf Abdinasir Warfa", "2210213622"),
    ("Murut Tsegu Gebretsadik", "2210205569"),
    ("Abdrizak Hashim Ali", "2210213569"),
]
SUPERVISOR = "Dr.Öğr.Üyesi Sohaib K. M. Abujayyab"

# Every page shows title, names, supervisor
st.sidebar.title("CME434 GIS Final Project")
st.sidebar.markdown(f"**{PROJECT_TITLE}**")
st.sidebar.markdown("**Group Members:**")
for name, sid in STUDENTS:
    st.sidebar.markdown(f"- {name} ({sid})")
st.sidebar.markdown(f"**Supervisor:** {SUPERVISOR}")
st.sidebar.markdown("**Course:** CME434 Geographic Information Systems, Karabük University")

# ---------------- LOAD DATA & MODEL ----------------
@st.cache_data
def load_data():
    data = pd.read_csv('data/final_ml_dataset.csv')
    heatmap = pd.read_csv('data/land_value_map.csv')
    return data, heatmap

@st.cache_resource
def load_model():
    model_path = 'models/lightgbm_model.pkl'
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

df, map_df = load_data()
model = load_model()

# The model was trained with dummy-encoded categoricals; we recreate the same encoding
df_model = pd.get_dummies(df, columns=['imar_durumu', 'gabari_text'], drop_first=True)
drop_cols = ['ilan_no', 'url', 'fiyat_tl', 'unit_tl_m2', 'ilan_tarihi', 'collected_on',
             'maps_link', 'tapu_durumu', 'kimden', 'gabari', 'lat', 'lon', 'ilce',
             'x', 'y', 'has_kaks']  # has_kaks kept as feature in training, but if missing, ok
# Rebuild exact feature list from model if available
if model is not None:
    model_features = model.feature_name_
else:
    model_features = [c for c in df_model.columns if c not in drop_cols]

def build_features(editable_row):
    """Take a dict of feature values and return a 1-row DF with all model features."""
    row = dict(editable_row)
    # Ensure dummy columns exist
    for col in ['imar_durumu_konut', 'imar_durumu_tarla', 'imar_durumu_villa',
                'imar_durumu_ticari + konut', 'imar_durumu_bağ & bahçe',
                'imar_durumu_arazi', 'imar_durumu_sanayi', 'imar_durumu_sağlık',
                'gabari_text_numeric_or_nan', 'gabari_text_serbest']:
        if col not in row:
            row[col] = 0
    out = pd.DataFrame([row])
    # Reindex to model features, fill missing with 0
    out = out.reindex(columns=model_features, fill_value=0)
    return out

# ---------------- TABS ----------------
tabs = st.tabs(["🗺️ Map & Search", "⚖️ Fair Price Check", "🔮 Scenario Simulation",
                "📊 Price Index", "🔄 Model Retrain"])

# ================= TAB 1: MAP & SEARCH =================
with tabs[0]:
    st.header("Search & Visualize Listings")
    col1, col2, col3 = st.columns(3)
    with col1:
        budget = st.number_input("Max Budget (TL)", min_value=0, value=5000000, step=100000)
    with col2:
        m2_min = st.number_input("Min Area (m²)", min_value=0, value=500, step=100)
    with col3:
        imar_filter = st.selectbox("Filter by Zoning (İmar)", ["All"] + sorted(df['imar_durumu'].dropna().unique()))

    filtered = df[(df['fiyat_tl'] <= budget) & (df['m2'] >= m2_min)]
    if imar_filter != "All":
        filtered = filtered[filtered['imar_durumu'] == imar_filter]

    m = folium.Map(location=[40.7350, 31.6061], zoom_start=10)
    # heatmap points
    for _, row in map_df.iloc[::10].iterrows():
        price = row['predicted_price_m2']
        color = 'red' if price > 2000 else 'green' if price < 200 else 'orange'
        folium.CircleMarker(location=[row['lat'], row['lon']], radius=3,
                            color=color, fill=True, fill_opacity=0.4).add_to(m)
    # listings
    for _, row in filtered.iterrows():
        popup = f"<b>İlan:</b> {row.get('ilan_no','-')}<br><b>Price:</b> {row['fiyat_tl']:,.0f} TL<br><b>Area:</b> {row['m2']} m²<br><b>Unit Price:</b> {row['unit_tl_m2']:.0f} TL/m²"
        folium.Marker([row['lat'], row['lon']],
                      popup=folium.Popup(popup, max_width=300),
                      icon=folium.Icon(color='blue', icon='home')).add_to(m)
    st_folium(m, width=1000, height=500, returned_objects=[])

    st.subheader("Best-Value Options (lowest unit price in filter)")
    st.dataframe(filtered.sort_values('unit_tl_m2').head(10)[['ilce', 'imar_durumu', 'm2', 'fiyat_tl', 'unit_tl_m2']])

    # Download results
    csv = filtered.to_csv(index=False).encode('utf-8-sig')
    st.download_button("⬇️ Download filtered valuation results (CSV)", data=csv,
                       file_name="valuation_results.csv", mime="text/csv")

# ================= TAB 2: FAIR PRICE CHECK =================
with tabs[1]:
    st.header("Fair-Price Checker")
    col1, col2 = st.columns(2)
    with col1:
        asking_price = st.number_input("Asking Price (TL)", value=1000000, step=50000)
        area = st.number_input("Area (m²)", value=1000, step=50)
        imar = st.selectbox("İmar Durumu", sorted(df['imar_durumu'].dropna().unique()))
        kaks = st.number_input("Kaks (Emsal)", value=0.4, step=0.05)
        gabari = st.number_input("Gabari (m)", value=6.5, step=0.5)
    with col2:
        lat_in = st.number_input("Latitude", value=float(df['lat'].median()), format="%.6f")
        lon_in = st.number_input("Longitude", value=float(df['lon'].median()), format="%.6f")
        use_model = st.checkbox("Use ML model prediction (if model loaded)", value=True)

    if st.button("Check Fair Price"):
        asking_unit = asking_price / area
        if use_model and model is not None:
            # Build feature row from median values and override inputs
            base = df_model.median(numeric_only=True).to_dict()
            base['m2'] = area
            base['kaks_emsal'] = kaks
            base['gabari_num'] = gabari
            base['has_kaks'] = 1 if kaks > 0 else 0
            for col in df_model.columns:
                if col.startswith('imar_durumu_'):
                    base[col] = 0
            key = f'imar_durumu_{imar}'
            if key in base:
                base[key] = 1
            X_row = build_features(base)
            predicted_unit = float(model.predict(X_row)[0])
        else:
            predicted_unit = float(df['unit_tl_m2'].median())

        diff = (asking_unit - predicted_unit) / predicted_unit
        st.write(f"**Predicted Unit Price:** {predicted_unit:,.0f} TL/m²")
        if diff > 0.15:
            st.error(f"⚠️ Overpriced by {diff*100:.1f}%")
        elif diff < -0.15:
            st.success(f"✅ Underpriced by {abs(diff)*100:.1f}%")
        else:
            st.info("⚖️ Fairly priced (within ±15%)")

# ================= TAB 3: SCENARIO SIMULATION =================
with tabs[2]:
    st.header("Scenario Simulation")
    st.write("Change zoning/height/accessibility and see the change in predicted value.")
    col1, col2, col3 = st.columns(3)
    with col1:
        sc_emsal = st.slider("Kaks (Emsal)", 0.0, 2.0, 0.4, 0.05)
        sc_gabari = st.slider("Gabari (m)", 0.0, 20.0, 6.5, 0.5)
    with col2:
        sc_park = st.slider("Distance to park (m)", 0, 20000, 5000, 500)
        sc_transport = st.slider("Distance to transport (m)", 0, 20000, 5000, 500)
    with col3:
        sc_m2 = st.number_input("Parcel area (m²)", value=1000, step=100)
        sc_imar = st.selectbox("Zoning", sorted(df['imar_durumu'].dropna().unique()), key="sc_imar")

    base = df_model.median(numeric_only=True).to_dict()
    base['m2'] = sc_m2
    base['kaks_emsal'] = sc_emsal
    base['gabari_num'] = sc_gabari
    base['has_kaks'] = 1 if sc_emsal > 0 else 0
    base['dist_to_park'] = sc_park
    base['dist_to_transport'] = sc_transport
    for col in df_model.columns:
        if col.startswith('imar_durumu_'):
            base[col] = 0
    key = f'imar_durumu_{sc_imar}'
    if key in base:
        base[key] = 1

    if model is not None:
        X_sc = build_features(base)
        pred_sc = float(model.predict(X_sc)[0])
        st.metric("Predicted unit price (TL/m²)", f"{pred_sc:,.0f}")
        st.caption("Baseline median: {:,} TL/m²".format(int(df['unit_tl_m2'].median())))
    else:
        st.warning("Model file not found.")

# ================= TAB 4: PRICE INDEX =================
with tabs[3]:
    st.header("Price Index Map (Study-area median = 100)")
    median_pred = map_df['predicted_price_m2'].median()
    map_df['index'] = (map_df['predicted_price_m2'] / median_pred) * 100

    m2 = folium.Map(location=[40.7350, 31.6061], zoom_start=10)
    for _, row in map_df.iloc[::10].iterrows():
        idx = row['index']
        color = 'darkred' if idx > 150 else 'red' if idx > 110 else 'orange' if idx > 90 else 'green'
        folium.CircleMarker(location=[row['lat'], row['lon']], radius=3,
                            color=color, fill=True, fill_opacity=0.5).add_to(m2)
    st_folium(m2, width=1000, height=500, returned_objects=[])
    st.markdown("**Legend:** Dark red = >150 (expensive), Red = 110–150, Orange = 90–110 (fair), Green = <90 (cheap). Median = 100.")

# ================= TAB 5: MODEL RETRAIN =================
with tabs[4]:
    st.header("Upload New Data & Retrain Model")
    uploaded = st.file_uploader("Upload new listings CSV (must include same columns as final_ml_dataset.csv)", type=["csv"])
    if uploaded is not None:
        try:
            new_df = pd.read_csv(uploaded)
            st.write(f"Uploaded {len(new_df)} rows.")
            # Basic validation
            required_cols = ['lat', 'lon', 'm2', 'fiyat_tl']
            missing = [c for c in required_cols if c not in new_df.columns]
            if missing:
                st.error(f"Missing required columns: {missing}")
            else:
                st.success("Column validation passed.")
                if st.button("Retrain LightGBM with uploaded data"):
                    # Before metrics
                    combined = pd.concat([df, new_df], ignore_index=True)
                    combined = pd.get_dummies(combined, columns=['imar_durumu', 'gabari_text'], drop_first=True)
                    feature_cols = model.feature_name_
                    for c in feature_cols:
                        if c not in combined.columns:
                            combined[c] = 0
                    X_all = combined[feature_cols]
                    y_all = combined['unit_tl_m2'] if 'unit_tl_m2' in combined.columns else combined['fiyat_tl'] / combined['m2']
                    # Simple 5-fold CV
                    from sklearn.model_selection import KFold
                    kf = KFold(n_splits=5, shuffle=True, random_state=42)
                    before_r2, after_r2, before_rmse, after_rmse = [], [], [], []
                    for tr, te in kf.split(X_all):
                        m_old = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, verbose=-1)
                        m_old.fit(X_all.iloc[tr], y_all.iloc[tr])
                        p_old = m_old.predict(X_all.iloc[te])
                        before_r2.append(r2_score(y_all.iloc[te], p_old))
                        before_rmse.append(np.sqrt(mean_squared_error(y_all.iloc[te], p_old)))
                    st.metric("Before Retrain R² (mean)", f"{np.mean(before_r2):.3f}")
                    st.metric("Before Retrain RMSE (mean)", f"{np.mean(before_rmse):.0f}")
                    new_model = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, max_depth=6, verbose=-1)
                    new_model.fit(X_all, y_all)
                    joblib.dump(new_model, 'models/lightgbm_model_updated.pkl')
                    st.success(f"Model retrained on {len(X_all)} rows and saved as lightgbm_model_updated.pkl (version {datetime.datetime.now().isoformat()})")
        except Exception as e:
            st.error(f"Error: {e}")

st.warning("⚠️ Disclaimer: These results are guidance only and not an official appraisal by a licensed valuation expert.")
