
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Customer Segmentation")

# Load trained components
scaler = joblib.load("scaler.pkl")
kmeans = joblib.load("kmeans.pkl")

st.title("Customer Segmentation")
st.write("Predict which customer segment a customer belongs to.")

st.subheader("Customer Information")

income = st.number_input("Income", min_value=0.0)
spending = st.number_input("Total Spending", min_value=0.0)
purchases = st.number_input("Total Purchases", min_value=0)
recency = st.number_input("Recency (days)", min_value=0)
children = st.number_input("Total Children", min_value=0)

if st.button("Predict Segment"):

    customer = pd.DataFrame([[
        income, spending, purchases, recency, children
    ]], columns=[
        'Income',
        'TotalSpending',
        'TotalPurchases',
        'Recency',
        'TotalChildren'
    ])

    customer_scaled = scaler.transform(customer)

    cluster = kmeans.predict(customer_scaled)[0]

    st.subheader("Prediction")

    if cluster == 0:
        st.success("Cluster 0: Low-Spending Customers")
        st.write("Recommendation: Affordable bundles, discounts and incentives to increase purchasing activity.")

    else:
        st.success("Cluster 1: High-Value Customers")
        st.write("Recommendation: Loyalty rewards, premium offers and customer retention strategies.")
