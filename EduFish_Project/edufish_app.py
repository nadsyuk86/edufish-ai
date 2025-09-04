import streamlit as st
import pandas as pd
import pickle

# Load model and data
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
data = pd.read_csv("fish_diseases.csv")

st.title("🐟 EduFish AI - Sistem Diagnosis Penyakit Ikan")
st.write("Masukkan simptom ikan anda, dan AI akan cadangkan penyakit & rawatan asas.")

# Input from user
symptom = st.text_area("Masukkan simptom ikan:")

if st.button("Diagnos"):
    if symptom.strip():
        X = vectorizer.transform([symptom])
        prediction = model.predict(X)[0]

        # Get treatment suggestion
        treatment = data[data["disease"] == prediction]["treatment"].values[0]

        st.success(f"👉 Penyakit: {prediction}")
        st.info(f"💊 Rawatan Asas: {treatment}")
    else:
        st.warning("Sila masukkan simptom ikan.")
