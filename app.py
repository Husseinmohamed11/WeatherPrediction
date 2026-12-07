import streamlit as st
import pandas as pd
import joblib
import numpy as np

# تحميل الموديلات المحفوظة
model = joblib.load('weather_model.pkl')
scaler = joblib.load('scaler.pkl')
le = joblib.load('label_encoder.pkl')

# عنوان التطبيق
st.title("Weather Prediction App 🌤️🌧️")
st.write("Enter the weather details below to predict if it will be Sunny or Rainy.")

# إدخال البيانات من المستخدم
temp = st.number_input("Temperature (°C)", min_value=-10.0, max_value=60.0, value=25.0)
humidity = st.slider("Humidity (%)", 0, 100, 50)
pressure = st.number_input("Pressure (hPa)", min_value=900.0, max_value=1100.0, value=1013.0)
wind = st.number_input("Wind Speed (km/h)", min_value=0.0, max_value=150.0, value=10.0)
cloud = st.slider("Cloud Cover (0-10)", 0, 10, 5)

# زر التوقع
if st.button("Predict Weather"):
    # تجهيز البيانات بنفس طريقة التدريب
    input_data = np.array([[temp, humidity, pressure, wind, cloud]])
    input_data_scaled = scaler.transform(input_data)
    
    # التوقع
    prediction = model.predict(input_data_scaled)
    result = le.inverse_transform(prediction)[0]
    
    # عرض النتيجة
    if result == "Sunny":
        st.success(f"The predicted weather is: **{result}** ☀️")
    else:
        st.info(f"The predicted weather is: **{result}** 🌧️")