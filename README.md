[![DOI](https://zenodo.org/badge/github/1494470447.svg)](https://doi.org/10.5281/zenodo.25139256)

# A GIS and ML-Based Land Parcel Valuation System for Decision Support

**Course:** CME434 Geographic Information Systems
**University:** Karabük University, Department of Computer Engineering
**Supervisor:** Dr.Öğr.Üyesi Sohaib K. M. Abujayyab

## Group Members
- MURUTS TSE - [Student Number]
- [Teammate Name] - [Student Number]

## Live Web Application
(https://cme434landvaluation-jigel5ydvydzdy3jicbyfc.streamlit.app)

## Project Overview
This project is a Decision Support System designed to estimate land values (TL/m²) in Bolu, Turkey. It uses a dataset of 395 manually collected "Satılık Arsa" (land for sale) listings. 

We built a spatial regression dataset using 19 features, including:
- **Ad Details:** Area (m²), Zoning (İmar), Emsal, and Gabari.
- **Accessibility (OSM):** Distances to schools, hospitals, parks, public transport, main roads, rivers, and the city center.
- **Remote Sensing (GEE):** NDVI (Vegetation), NDBI (Built-up), MNDWI (Water), Elevation, Slope, and Built-up share.

We trained and compared three machine learning models: Random Forest, XGBoost, and LightGBM. The best model (LightGBM) was evaluated using Spatial Block Cross-Validation and explained using SHAP values.

## Repository Structure
- `app.py`: The Streamlit web application code.
- `requirements.txt`: Required Python libraries for the app.
- `data/`: Processed datasets (cleaned listings, and the predicted land value map).
- `models/`: The trained LightGBM model file (`.pkl`).

## How to Run Locally
1. Clone this repository.
2. Install the requirements: `pip install -r requirements.txt`
3. Run the Streamlit app: `streamlit run app.py`

## Disclaimer
The results provided by this system are guidance only and not an official appraisal by a licensed valuation expert. Raw listing URLs and seller contact information have been excluded to respect privacy and website terms of service.
