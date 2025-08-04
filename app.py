import streamlit as st
import numpy as np
import pandas as pd
import pickle
from fuzzywuzzy import process
import ast
from fpdf import FPDF
import base64
from io import BytesIO
import requests

# Load datasets
sym_des = pd.read_csv("kaggle_dataset/symptoms_df.csv")
precautions = pd.read_csv("kaggle_dataset/precautions_df.csv")
workout = pd.read_csv("kaggle_dataset/workout_df.csv")
description = pd.read_csv("kaggle_dataset/description.csv")
medications = pd.read_csv("kaggle_dataset/medications.csv")
diets = pd.read_csv("kaggle_dataset/diets.csv")

# Load model
Rf = pickle.load(open('model/RandomForest.pkl', 'rb'))

# Process symptoms and diseases
with open("model/symptoms_list.pkl", "rb") as f:
    symptoms_list = pickle.load(f)

with open("model/diseases_list.pkl", "rb") as f:
    diseases_list = pickle.load(f)

symptoms_list_processed = {
    symptom.replace('_', ' ').lower(): idx
    for idx, symptom in enumerate(symptoms_list)
}

# Functions
def information(predicted_dis):
    desc = description[description['Disease'] == predicted_dis]['Description']
    disease_desciption = desc.values[0] if not desc.empty else "No description available."
    
    prec = precautions[precautions['Disease'] == predicted_dis][['Precaution_1', 'Precaution_2', 'Precaution_3', 'Precaution_4']]
    disease_precautions = prec.values[0] if not prec.empty else ["No precautions found."]

    meds = medications[medications['Disease'] == predicted_dis]['Medication']
    disease_medications = meds.values[0] if not meds.empty else "[]"

    diet = diets[diets['Disease'] == predicted_dis]['Diet']
    disease_diet = diet.values[0] if not diet.empty else "[]"

    wo = workout[workout['disease'] == predicted_dis]['workout']
    disease_workout = wo.values[0] if not wo.empty else "No workout plan available."

    return disease_desciption, disease_precautions, disease_medications, disease_diet, disease_workout

def predicted_value(patient_symptoms):
    i_vector = np.zeros(len(symptoms_list_processed))
    for i in patient_symptoms:
        i_vector[symptoms_list_processed[i]] = 1
    pred_index = Rf.predict([i_vector])[0]
    return diseases_list[pred_index] if isinstance(pred_index, int) else diseases_list[int(pred_index)]

def correct_spelling(symptom):
    closest_match, score = process.extractOne(symptom, symptoms_list_processed.keys())
    return closest_match if score >= 80 else None

def get_image_url(disease):
    try:
        disease = disease.replace(" ", "+")
        return f"https://source.unsplash.com/600x300/?{disease},medical"
    except:
        return "https://source.unsplash.com/600x300/?health"

def generate_pdf(disease, dis_des, precautions, meds, diet, workout):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    
    pdf.cell(200, 10, txt=f"Disease Report: {disease}", ln=True)
    pdf.ln(10)
    pdf.multi_cell(0, 10, txt=f"Description:\n{dis_des}")
    pdf.ln(5)
    pdf.multi_cell(0, 10, txt=f"Precautions:\n{', '.join(precautions)}")
    pdf.ln(5)
    pdf.multi_cell(0, 10, txt=f"Medications:\n{', '.join(meds)}")
    pdf.ln(5)
    pdf.multi_cell(0, 10, txt=f"Diet Recommendations:\n{', '.join(diet)}")
    pdf.ln(5)
    pdf.multi_cell(0, 10, txt=f"Workout Suggestions:\n{(workout)}")

    # Save to BytesIO
    pdf_output = pdf.output(dest='S').encode('latin-1')
    buffer = BytesIO(pdf_output)
    b64 = base64.b64encode(buffer.getvalue()).decode()
    href = f'<a href="data:application/octet-stream;base64,{b64}" download="report.pdf">📄 Download Report PDF</a>'
    return href

# Streamlit UI
st.title("🧠 AI HealthLens - Disease Prediction App")

st.write("### Enter your symptoms below:")
symptoms = list(symptoms_list_processed.keys())
selected_symptoms = st.multiselect("Select Symptoms", options=symptoms)

col1, col2 = st.columns([1, 1])
predict = col1.button("🔍 Predict")

if predict:
    if not selected_symptoms:
        st.warning("⚠️ Please select at least one symptom.")
    else:
        corrected_symptoms = []
        for symptom in selected_symptoms:
            corrected = correct_spelling(symptom)
            if corrected:
                corrected_symptoms.append(corrected)
            else:
                st.error(f"❌ Symptom '{symptom}' not recognized.")
                st.stop()

        predicted_disease = predicted_value(corrected_symptoms)
        dis_des, precautions_data, medications_data, rec_diet_data, workout_plan = information(predicted_disease)

        my_precautions = precautions_data
        medications = ast.literal_eval(medications_data) if isinstance(medications_data, str) else []
        rec_diet = ast.literal_eval(rec_diet_data) if isinstance(rec_diet_data, str) else []

       ## st.image(get_image_url(predicted_disease), use_container_width=True)

        st.success(f"🎯 **Predicted Disease**: {predicted_disease}")
        st.markdown(f"**📝 Description**: {dis_des}")
        precautions_cleaned = [str(p) for p in my_precautions if pd.notna(p)]
        st.markdown(f"**🛡️ Precautions**: {', '.join(precautions_cleaned)}")
        st.markdown(f"**💊 Medications**: {', '.join(medications)}")
        st.markdown(f"**🥗 Recommended Diet**: {', '.join(rec_diet)}")
        st.markdown(f"**🏃 Workout Plan**: {workout_plan}")

        st.markdown("---")
        st.markdown(generate_pdf(predicted_disease, dis_des, my_precautions, medications, rec_diet, workout_plan), unsafe_allow_html=True)
