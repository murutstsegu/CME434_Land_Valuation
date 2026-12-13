
import streamlit as st
import pandas as pd
import folium
from streamlit_folium import st_folium

st.set_page_config(page_title="Bolu Land Valuation", layout="wide")

st.sidebar.image("https://upload.wikimedia.org/wikipedia/tr/0/07/Karab%C3%BCk_%C3%9Cniversitesi_logo.png", width=100)
st.sidebar.header("CME434 GIS Final Project")
st.sidebar.write("**Students:** [GROUP MEMBERS]")
st.sidebar.write("**Students:** [Yusuf abdinasir warfa]")
st.sidebar.write("**Students:** [Muruts Tsegu Gebretsadik]")
st.sidebar.write("**Students:** [Abdirizak Hashim Ali]")
st.sidebar.write("**Supervisor:** Dr.Öğr.Üyesi Sohaib K M Abujayyab")
st.sidebar.write("**Course:** Geographic Information Systems")

st.title("🏡 Bolu Land Parcel Valuation System")
st.markdown("This Decision Support System uses Machine Learning and GIS to estimate land values in Bolu, Turkey.")

@st.cache_data
def load_data():
    data = pd.read_csv('data/final_ml_dataset.csv')
    heatmap = pd.read_csv('data/land_value_map.csv')
    return data, heatmap

try:
    df, map_df = load_data()

    st.sidebar.header("Filter Listings")
    budget = st.sidebar.number_input("Max Budget (TL)", min_value=0, value=5000000, step=100000)
    m2_min = st.sidebar.number_input("Min Area (m²)", min_value=0, value=500, step=100)
    imar_filter = st.sidebar.selectbox("Zoning (İmar)", df['imar_durumu'].unique())

    filtered_df = df[(df['fiyat_tl'] <= budget) & (df['m2'] >= m2_min) & (df['imar_durumu'] == imar_filter)]

    col1, col2 = st.columns([2, 1])
    
    with col1:
        m = folium.Map(location=[40.7350, 31.6061], zoom_start=10)
        
        for idx, row in filtered_df.iterrows():
            popup_text = f"<b>İlan:</b> {row['ilan_no']}<br><b>Price:</b> {row['fiyat_tl']:,.0f} TL<br><b>Area:</b> {row['m2']} m²<br><b>Unit Price:</b> {row['unit_tl_m2']:.0f} TL/m²"
            folium.Marker(
                [row['lat'], row['lon']],
                popup=folium.Popup(popup_text, max_width=300),
                icon=folium.Icon(color='blue', icon='home')
            ).add_to(m)
            
        sample_heatmap = map_df.iloc[::10]
        for idx, row in sample_heatmap.iterrows():
            price = row['predicted_price_m2']
            color = 'red' if price > 2000 else 'green' if price < 200 else 'orange'
            folium.CircleMarker(
                location=[row['lat'], row['lon']],
                radius=3, color=color, fill=True, fill_opacity=0.4
            ).add_to(m)
            
        st_folium(m, width=800, height=500, returned_objects=[])

    with col2:
        st.header("Fair-Price Checker")
        asking_price = st.number_input("Asking Price (TL)", value=1000000)
        area = st.number_input("Area (m²)", value=1000)
        
        if st.button("Check Fair Price"):
            asking_unit = asking_price / area
            predicted_unit = df['unit_tl_m2'].median()
            difference = (asking_unit - predicted_unit) / predicted_unit
            
            st.write(f"**Predicted Unit Price:** {predicted_unit:.0f} TL/m²")
            if difference > 0.15:
                st.error(f"⚠️ Overpriced by {difference*100:.1f}%")
            elif difference < -0.15:
                st.success(f"✅ Underpriced by {abs(difference)*100:.1f}%")
            else:
                st.info("⚖️ Fairly priced (within ±15%)")

    st.warning("Disclaimer: These results are guidance only and not an official appraisal by a licensed valuation expert.")

except Exception as e:
    st.error(f"Error loading data: {e}")
