import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import os

# Fix paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "model.pkl")
data_path = os.path.join(BASE_DIR, "data.csv")

# Load model
model = pickle.load(open(model_path, "rb"))

# Page config
st.set_page_config(page_title="House Price Predictor", layout="wide")

# Title
st.title("🏠 House Price Prediction System")
st.markdown("### Predict property prices using Machine Learning")

# Image (UI upgrade)
st.image("https://images.unsplash.com/photo-1568605114967-8130f3a36994", use_container_width=True)

# Sidebar inputs
st.sidebar.header("🏡 Enter Property Details")

sqft = st.sidebar.slider("Square Feet", 500, 5000, 1500)
bedrooms = st.sidebar.slider("Bedrooms", 1, 6, 3)
bathrooms = st.sidebar.slider("Bathrooms", 1, 5, 2)

# Prediction
if st.sidebar.button("🔍 Predict Price"):
    result = model.predict([[sqft, bedrooms, bathrooms]])
    price = int(result[0])

    st.success(f"💰 Estimated Price: ₹ {price:,}")

    st.info(f"""
    📊 Details:
    - Area: {sqft} sqft
    - Bedrooms: {bedrooms}
    - Bathrooms: {bathrooms}
    """)

# Charts
st.markdown("---")
st.subheader("📈 Market Insights")

data = pd.read_csv(data_path)

# Scatter plot
st.write("### Price vs Square Footage")
fig, ax = plt.subplots()
ax.scatter(data['sqft'], data['price'])
ax.set_xlabel("Square Feet")
ax.set_ylabel("Price")
st.pyplot(fig)

# Histogram
st.write("### Bedrooms Distribution")
fig2, ax2 = plt.subplots()
ax2.hist(data['bedrooms'])
ax2.set_xlabel("Bedrooms")
ax2.set_ylabel("Count")
st.pyplot(fig2)

# About
st.markdown("---")
st.subheader("🏡 About Project")

st.write("""
This application predicts house prices using a Linear Regression model.

🔧 Built with:
- Python
- Scikit-learn
- Streamlit
""")

# Footer
st.markdown("---")
st.write("✨ Developed by Divyanshu Raj")