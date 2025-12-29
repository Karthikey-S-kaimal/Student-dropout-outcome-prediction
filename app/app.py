import streamlit as st
import pickle
import pandas as pd
import numpy as np


st.set_page_config(
    page_title="Student Risk & Outcome Predictor",
    layout="centered"
)

st.title("🎓 Student Dropout & Performance Prediction System")


@st.cache_resource
def load_models():
    with open("xgb_dropout_pipeline.pkl", "rb") as f:
        dropout_model = pickle.load(f)

    with open("best_student_pipeline.pkl", "rb") as f:
        outcome_model = pickle.load(f)

    return dropout_model, outcome_model


dropout_model, outcome_model = load_models()


OUTCOME_LABEL_MAP = {
    0: "Distinction 🏆",
    1: "Fail ❌",
    2: "Pass ✅",
    3: "Withdrawn ⚠️"
}

OUTCOME_DESCRIPTION = {
    0: "Excellent performance with top scores.",
    1: "Did not meet minimum academic requirements.",
    2: "Successfully completed the course.",
    3: "Withdrew before course completion."
}


OUTCOME_FEATURES = [
    'dropout_flag', 'dropped_out', 'dropout_timing',
    'id_student', 'code_module', 'code_presentation',
    'num_of_prev_attempts', 'studied_credits',
    'module_presentation_length', 'days_enrolled',
    'registered_early', 'days_late_registration',
    'total_clicks', 'active_days', 'persistence_ratio',
    'num_assessments', 'avg_score', 'max_score',
    'avg_submission_delay', 'banked_percentage',
    'forumng', 'oucontent', 'resource', 'page', 'quiz',
    'subpage', 'homepage', 'glossary', 'dataplus',
    'dualpane', 'folder', 'url', 'htmlactivity',
    'externalquiz', 'questionnaire', 'ouelluminate',
    'ouwiki', 'sharedsubpage', 'repeatactivity',
    'oucollaborate', 'gender', 'region',
    'highest_education', 'imd_band', 'age_band',
    'disability', 'registration_timing'
]

CATEGORICAL_COLS = [
    'gender', 'region', 'highest_education',
    'imd_band', 'age_band', 'disability',
    'registration_timing', 'code_module',
    'code_presentation'
]


def get_risk_level(prob):
    if prob >= 0.65:
        return "HIGH RISK 🔴"
    elif prob >= 0.40:
        return "MEDIUM RISK 🟡"
    else:
        return "LOW RISK 🟢"


def build_input_dataframe(user_inputs: dict):
    df = pd.DataFrame([{col: 0 for col in OUTCOME_FEATURES}])

  
    df['id_student'] = 0
    df['code_module'] = 'AAA'
    df['code_presentation'] = '2013J'

   
    df['dropout_flag'] = 0
    df['dropped_out'] = 0
    df['dropout_timing'] = 'None'

    for key, value in user_inputs.items():
        if key in df.columns:
            df[key] = value

    for col in CATEGORICAL_COLS + ['dropout_timing']:
        if col in df.columns:
            df[col] = df[col].astype(str)

    return df


st.subheader("🧾 Student Information")

gender = st.selectbox("Gender", ["M", "F"])
region = st.selectbox("Region", [
    "East Anglian Region", "Scotland", "London",
    "South East Region", "North Western Region"
])
highest_education = st.selectbox("Highest Education", [
    "HE Qualification", "A Level or Equivalent", "Lower Than A Level"
])
imd_band = st.selectbox("IMD Band", [
    "0-10%", "10-20%", "20-30%", "30-40%", "40-50%",
    "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"
])
age_band = st.selectbox("Age Band", ["0-35", "35-55", "55<="])
disability = st.selectbox("Disability", ["N", "Y"])
registration_timing = st.selectbox("Registration Timing", ["Early", "On Time", "Late"])

num_of_prev_attempts = st.number_input("Previous Attempts", 0, 10, 0)
studied_credits = st.number_input("Studied Credits", 0, 200, 60)
module_presentation_length = st.number_input("Module Length (days)", 0, 500, 268)
registered_early = st.selectbox("Registered Early?", [0, 1])
days_late_registration = st.number_input("Days Late Registration", 0, 100, 0)


if st.button("🔍 Predict"):

    user_inputs = {
        "gender": gender,
        "region": region,
        "highest_education": highest_education,
        "imd_band": imd_band,
        "age_band": age_band,
        "disability": disability,
        "registration_timing": registration_timing,
        "num_of_prev_attempts": num_of_prev_attempts,
        "studied_credits": studied_credits,
        "module_presentation_length": module_presentation_length,
        "registered_early": registered_early,
        "days_late_registration": days_late_registration
    }

    input_df = build_input_dataframe(user_inputs)

  
    dropout_pred = int(dropout_model.predict(input_df)[0])
    dropout_prob = float(dropout_model.predict_proba(input_df)[0][1])

    dropout_label = "Dropout ❌" if dropout_pred == 1 else "Completed ✅"
    risk_level = get_risk_level(dropout_prob)

    
    outcome_class = int(outcome_model.predict(input_df)[0])
    outcome_probs = outcome_model.predict_proba(input_df)[0]

    outcome_label = OUTCOME_LABEL_MAP[outcome_class]

    outcome_prob_map = {
        OUTCOME_LABEL_MAP[i]: round(float(p * 100), 2)
        for i, p in enumerate(outcome_probs)
    }

  
    st.subheader("📊 Prediction Results")

    st.markdown("### 🚨 Dropout Risk")
    st.write(f"**Prediction:** {dropout_label}")
    st.write(f"**Probability:** {round(dropout_prob * 100, 2)} %")
    st.write(f"**Risk Level:** {risk_level}")

    st.markdown("### 🎓 Final Academic Outcome")
    st.write(f"**Predicted Outcome:** {outcome_label}")
    st.info(OUTCOME_DESCRIPTION[outcome_class])

    st.markdown("### 📈 Outcome Probabilities")
    for label, prob in outcome_prob_map.items():
        st.progress(prob / 100)
        st.write(f"{label}: **{prob}%**")
