import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

# Title
st.title("🩺 Smart Health Monitoring System")

# Load dataset
df = pd.read_csv("health_data.csv")

# Encode status
encoder = LabelEncoder()
df["Status_Encoded"] = encoder.fit_transform(df["Status"])

X = df[["Age", "Heart_Rate", "Body_Temperature", "Blood_Pressure"]]
y = df["Status_Encoded"]

# Train model
model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X, y)

# User Inputs
st.header("Enter Patient Details")

name = st.text_input("Enter Your Name")
age = st.number_input("Enter Age", min_value=0, max_value=120)
heart_rate = st.number_input("Heart Rate (BPM)", min_value=30, max_value=200)
body_temp = st.number_input("Body Temperature (°C)", min_value=30.0, max_value=45.0)
bp = st.number_input("Blood Pressure (mmHg)", min_value=50, max_value=200)

# Predict Button
if st.button("Check Health Status"):
    user_data = [[age, heart_rate, body_temp, bp]]
    prediction = model.predict(user_data)
    result = encoder.inverse_transform(prediction)[0]

    st.subheader(f"Patient Name: {name}")
    st.subheader(f"Health Status: {result}")

    # Alert message
    if result == "Critical":
        st.error("⚠️ Critical Condition! Consult doctor immediately.")
    elif result == "Warning":
        st.warning("⚠️ Warning! Monitor health regularly.")
    else:
        st.success("✅ Normal condition. Stay healthy!")

    # Graph
    st.subheader("Health Parameters Visualization")
    labels = ["Heart Rate", "Body Temperature", "Blood Pressure"]
    values = [heart_rate, body_temp, bp]

    plt.figure()
    plt.bar(labels, values)
    st.pyplot(plt)
