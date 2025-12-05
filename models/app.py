# =============================================================================
# FILE NAME: app.py
# DESCRIPTION: Inference Script (Loads model & predicts disease)
# =============================================================================

import pandas as pd
import numpy as np
import joblib
import os

# ---------------------------------------------------------
# 1. SETUP & LOADING
# ---------------------------------------------------------
print(">>> Loading AI Doctor System...")

# التأكد من وجود ملفات الموديل
if not os.path.exists('models/rf_model.joblib'):
    print("Error: Model files not found. Please run 'main.py' first!")
    exit()

# تحميل الموديل والأدوات المحفوظة
# Load the best trained model, encoder, and the symptoms list used during training
try:
    model = joblib.load('models/best_model.joblib')
    best_model_name = joblib.load('models/best_model_name.joblib')
    model_results = joblib.load('models/model_comparison_results.joblib')
    scaler = joblib.load('models/scaler.joblib')
    print(f"🎯 Loaded Best Model: {best_model_name}")
except FileNotFoundError:
    # Fallback to Random Forest if best model not found
    model = joblib.load('models/rf_model.joblib')
    best_model_name = "Random Forest"
    model_results = None
    scaler = None
    print("📝 Loaded Random Forest Model (Fallback)")

encoder = joblib.load('models/label_encoder.joblib')
symptoms_list = joblib.load('models/symptoms_list.joblib')

# تحميل ملفات الشرح والنصائح (لإعطاء تقرير كامل)
try:
    desc_df = pd.read_csv('symptom_Description.csv')
    prec_df = pd.read_csv('symptom_precaution.csv')
    print("System Loaded Successfully.\n")
except FileNotFoundError:
    print("Warning: Description or Precaution CSV files not found. Results will be limited.")
    desc_df = None
    prec_df = None

# ---------------------------------------------------------
# 2. HELPER FUNCTIONS
# ---------------------------------------------------------

def clean_text(text):
    """Standardize symptom text to match training data format"""
    if isinstance(text, str):
        return text.strip().replace('_', ' ')
    return text

def get_disease_info(disease_name):
    """Fetches description and precautions for a given disease"""
    info = {"description": "Not Available", "precautions": []}
    
    if desc_df is not None:
        # Fetch Description
        desc_row = desc_df[desc_df['Disease'] == disease_name]
        if not desc_row.empty:
            info["description"] = desc_row['Description'].values[0]
            
    if prec_df is not None:
        # Fetch Precautions
        prec_row = prec_df[prec_df['Disease'] == disease_name]
        if not prec_row.empty:
            # Get columns Precaution_1 to Precaution_4
            p_list = prec_row.iloc[0, 1:].dropna().tolist()
            info["precautions"] = [p.strip() for p in p_list]
            
    return info

def predict_disease(user_symptoms):
    """
    Main function to predict disease from a list of symptoms.
    """
    # 1. Create a zero vector representing all possible symptoms
    input_vector = np.zeros(len(symptoms_list))
    
    # 2. Map user input to the vector
    found_symptoms = []
    for symptom in user_symptoms:
        clean_symptom = clean_text(symptom)
        
        # Check if the symptom exists in our trained list
        if clean_symptom in symptoms_list:
            index = symptoms_list.index(clean_symptom)
            input_vector[index] = 1
            found_symptoms.append(clean_symptom)
        else:
            print(f"⚠️ Warning: Symptom '{symptom}' not recognized.")

    # If no valid symptoms found, return None
    if not found_symptoms:
        return None, None, None

    # 3. Prepare input for prediction (scale if needed)
    input_reshaped = [input_vector]
    
    # Scale input if using models that need scaling (SVM, Logistic Regression, KNN)
    if best_model_name in ['SVM', 'Logistic Regression', 'KNN'] and scaler is not None:
        input_reshaped = scaler.transform(input_reshaped)
    
    # 4. Predict using the loaded model
    prediction_index = model.predict(input_reshaped)[0]
    
    # 5. Get confidence score
    confidence = model.predict_proba(input_reshaped).max()
    
    # 6. Convert numerical label back to Disease Name
    predicted_disease = encoder.inverse_transform([prediction_index])[0]
    
    # 7. Get extra info
    disease_info = get_disease_info(predicted_disease)
    
    return predicted_disease, disease_info, confidence

# ---------------------------------------------------------
# 3. USER INTERFACE (CONSOLE)
# ---------------------------------------------------------
if __name__ == "__main__":
    print("="*70)
    print("   🤖 PROFESSIONAL AI MEDICAL DIAGNOSIS SYSTEM   ")
    print("="*70)
    
    # Display model information
    if model_results is not None:
        best_accuracy = model_results[model_results['Model'] == best_model_name]['Accuracy'].iloc[0]
        print(f"🎯 Current Model: {best_model_name}")
        print(f"📊 Model Accuracy: {best_accuracy*100:.2f}%")
        print(f"🔬 Total Models Compared: {len(model_results)}")
    else:
        print(f"📝 Current Model: {best_model_name}")
    
    print("-" * 70)
    
    # --- MULTIPLE TEST CASES ---
    test_cases = [
        (['itching', 'skin_rash', 'nodal_skin_eruptions'], '🦠 Fungal Infection Test'),
        (['chest_pain', 'vomiting', 'sweating', 'breathlessness'], '❤️ Heart Attack Test'),
        (['continuous_sneezing', 'chills', 'fatigue', 'cough'], '🤧 Common Cold Test'),
        (['fever', 'headache', 'nausea', 'muscle_pain'], '🤒 General Symptoms Test')
    ]

    for patient_symptoms, case_name in test_cases:
        print(f"\n{case_name}")
        print(f"📝 Input Symptoms: {patient_symptoms}")
        print("-" * 50)

        # Perform Prediction
        disease, info, confidence = predict_disease(patient_symptoms)

        if disease:
            print(f"🔍 DIAGNOSIS: ** {disease} **")
            print(f"🎯 Confidence: {confidence*100:.2f}%")
            print(f"🤖 Model Used: {best_model_name}")
            print(f"\n📖 Description:\n   {info['description']}")
            print(f"\n🛡️ Recommended Precautions:")
            for i, p in enumerate(info['precautions'], 1):
                print(f"   {i}. {p}")
        else:
            print("❌ Could not make a prediction. Please check symptom names.")
        
        print("\n" + "="*70)

    # Display model comparison summary if available
    if model_results is not None:
        print("\n📊 MODEL PERFORMANCE SUMMARY:")
        print("-" * 50)
        for _, row in model_results.head(3).iterrows():
            print(f"{row['Model']:<18} | Accuracy: {row['Accuracy']*100:5.2f}% | F1: {row['F1-Score']*100:5.2f}%")
        print("="*70)