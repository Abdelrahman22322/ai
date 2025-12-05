# =============================================================================
# FILE NAME: main.py
# DESCRIPTION: Full pipeline for Disease Prediction Project
# 1. EDA & Cleaning
# 2. Visualization
# 3. Model Training (Random Forest)
# 4. Saving the Model
# =============================================================================

# ---------------------------------------------------------
# 1. IMPORTS (All libraries go here at the top)
# ---------------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
import time
import warnings
warnings.filterwarnings('ignore')

# Configuration
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
pd.set_option('display.max_columns', None)

# ---------------------------------------------------------
# 2. LOADING DATA
# ---------------------------------------------------------
print(">>> STEP 1: Loading Data...")
try:
    df = pd.read_csv('dataset.csv')
    df_severity = pd.read_csv('Symptom-severity.csv')
    print("Files loaded successfully.\n")
except FileNotFoundError:
    print("Error: Files not found. Please check paths.")
    exit()

# ---------------------------------------------------------
# 3. DATA CLEANING & EDA
# ---------------------------------------------------------
print(">>> STEP 2: Cleaning & EDA...")

def clean_text(text):
    """Removes whitespaces and underscores to standardize text"""
    if isinstance(text, str):
        return text.strip().replace('_', ' ')
    return text

# Apply cleaning
df_severity['Symptom'] = df_severity['Symptom'].apply(clean_text)
cols = df.columns
df[cols] = df[cols].map(clean_text)
df = df.fillna(0) # Handle NaNs

# Fix specific typos found in dataset to match severity file
typo_corrections = {
    'dischromic  patches': 'dischromic patches',
    'spotting  urination': 'spotting urination',
    'foul smell of urine': 'foul smell of urine'
}
df = df.replace(typo_corrections)

# --- Feature Engineering (Severity Score) ---
severity_dict = dict(zip(df_severity['Symptom'], df_severity['weight']))

def calculate_severity(row):
    score = 0
    for i in range(1, 18):
        symptom = row[f'Symptom_{i}']
        if symptom in severity_dict:
            score += severity_dict[symptom]
    return score

df['Severity_Score'] = df.apply(calculate_severity, axis=1)

# --- Visualization 1: Disease Count ---
plt.figure(figsize=(15, 6))
sns.countplot(data=df, x='Disease', hue='Disease', palette='viridis', order=df['Disease'].value_counts().index, legend=False)
plt.title('Disease Distribution', fontsize=16)
plt.xticks(rotation=90)
plt.xlabel('Disease Name')
plt.ylabel('Number of Cases')
plt.tight_layout()
plt.show() # Display plot

# --- Visualization 2: Severity Distribution ---
plt.figure(figsize=(10, 6))
sns.histplot(df['Severity_Score'], kde=True, color='red', bins=30)
plt.title('Severity Score Distribution', fontsize=16)
plt.show() # Display plot

print("Cleaning and Visualization completed.\n")

# ---------------------------------------------------------
# 4. PREPARING DATA FOR MODEL (Vectorization)
# ---------------------------------------------------------
print(">>> STEP 3: Preparing Data for AI Model...")

# Get all unique symptoms to create the "columns" for our model
all_symptoms = df.iloc[:, 1:18].values.flatten()
all_symptoms = list(set([x for x in all_symptoms if x != 0]))
all_symptoms.sort()

# Create a binary matrix (0s and 1s)
df_encoded = pd.DataFrame(0, index=np.arange(len(df)), columns=all_symptoms)

# Fill the matrix: Set 1 if the patient has the symptom
for i, row in df.iterrows():
    patient_symptoms = [s for s in row[1:18] if s != 0]
    for symptom in patient_symptoms:
        if symptom in df_encoded.columns:
            df_encoded.loc[i, symptom] = 1

# Add Target
df_encoded['Disease'] = df['Disease']

# Split X (features) and y (target)
X = df_encoded.drop('Disease', axis=1)
y = df_encoded['Disease']

# Encode Target Label (Disease Name -> Number)
le = LabelEncoder()
y = le.fit_transform(y)

# Split Train/Test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Data ready. Features: {X.shape[1]}, Samples: {X.shape[0]}\n")

# ---------------------------------------------------------
# 5. MULTI-MODEL TRAINING & COMPARISON
# ---------------------------------------------------------
print(">>> STEP 4: Training & Comparing Multiple AI Models...")
print("🚀 Models to Compare: Random Forest, SVM, Decision Tree, Logistic Regression, KNN, Gradient Boosting")
print("-" * 80)

# Scale features for models that need it (SVM, Logistic Regression, KNN)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Define all models to compare
models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10, min_samples_split=5),
    'SVM': SVC(kernel='rbf', random_state=42, probability=True),
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10, min_samples_split=5),
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42, n_estimators=100)
}

# Store results for comparison
results = []
best_model = None
best_accuracy = 0
best_model_name = ""

# Train and evaluate each model
for name, model in models.items():
    print(f"\\n🔄 Training {name}...")
    start_time = time.time()
    
    # Use scaled data for models that need it
    if name in ['SVM', 'Logistic Regression', 'KNN']:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        cv_scores = cross_val_score(model, X_train, y_train, cv=5)
    
    training_time = time.time() - start_time
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()
    
    # Store results
    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'CV_Mean': cv_mean,
        'CV_Std': cv_std,
        'Training_Time': training_time
    })
    
    # Track best model
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_model_name = name
    
    print(f"✅ {name} - Accuracy: {accuracy*100:.2f}% | CV: {cv_mean*100:.2f}% (±{cv_std*2*100:.2f}%) | Time: {training_time:.2f}s")

# Create comparison DataFrame
results_df = pd.DataFrame(results)
results_df = results_df.sort_values('Accuracy', ascending=False)

print("\\n" + "="*80)
print("🏆 MODEL COMPARISON RESULTS")
print("="*80)
for _, row in results_df.iterrows():
    print(f"{row['Model']:<18} | Acc: {row['Accuracy']*100:5.2f}% | Prec: {row['Precision']*100:5.2f}% | Rec: {row['Recall']*100:5.2f}% | F1: {row['F1-Score']*100:5.2f}%")

print(f"\\n🥇 BEST MODEL: {best_model_name} with {best_accuracy*100:.2f}% accuracy")

# --- Visualization 3: Model Comparison ---
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

# Accuracy Comparison
sns.barplot(data=results_df, x='Accuracy', y='Model', palette='viridis', ax=ax1)
ax1.set_title('Model Accuracy Comparison', fontsize=14)
ax1.set_xlabel('Accuracy Score')

# F1-Score Comparison
sns.barplot(data=results_df, x='F1-Score', y='Model', palette='plasma', ax=ax2)
ax2.set_title('Model F1-Score Comparison', fontsize=14)
ax2.set_xlabel('F1-Score')

# Training Time Comparison
sns.barplot(data=results_df, x='Training_Time', y='Model', palette='coolwarm', ax=ax3)
ax3.set_title('Model Training Time Comparison', fontsize=14)
ax3.set_xlabel('Training Time (seconds)')

# Cross-Validation Scores
sns.barplot(data=results_df, x='CV_Mean', y='Model', palette='Set2', ax=ax4)
ax4.set_title('Cross-Validation Accuracy', fontsize=14)
ax4.set_xlabel('CV Accuracy Score')

plt.tight_layout()
plt.show()

# Feature Importance for tree-based models
if best_model_name in ['Random Forest', 'Decision Tree', 'Gradient Boosting']:
    feature_importance = pd.DataFrame({
        'symptom': X.columns,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False).head(15)
    
    print(f"\\n📊 TOP 15 MOST IMPORTANT SYMPTOMS ({best_model_name}):")
    print("-" * 60)
    for i, row in feature_importance.iterrows():
        print(f"{i+1:2d}. {row['symptom']:<25} | Importance: {row['importance']:.4f}")
    
    # --- Visualization 4: Feature Importance ---
    plt.figure(figsize=(12, 8))
    sns.barplot(data=feature_importance, x='importance', y='symptom', palette='RdYlBu_r')
    plt.title(f'Top 15 Most Important Symptoms - {best_model_name}', fontsize=16)
    plt.xlabel('Feature Importance Score')
    plt.ylabel('Symptoms')
    plt.tight_layout()
    plt.show()

print("-" * 80)

# ---------------------------------------------------------
# 6. SAVING THE BEST MODEL
# ---------------------------------------------------------
print(">>> STEP 5: Saving Best Model to 'models/' folder...")

if not os.path.exists('models'):
    os.makedirs('models')

# Save the best performing model and related components
joblib.dump(best_model, 'models/best_model.joblib')
joblib.dump(le, 'models/label_encoder.joblib')
joblib.dump(all_symptoms, 'models/symptoms_list.joblib')
joblib.dump(scaler, 'models/scaler.joblib')
joblib.dump(best_model_name, 'models/best_model_name.joblib')
joblib.dump(results_df, 'models/model_comparison_results.joblib')

# Also save Random Forest for backward compatibility
rf_model = models['Random Forest']
joblib.dump(rf_model, 'models/rf_model.joblib')

print(f"✅ SUCCESS: Best Model ({best_model_name}) saved successfully!")
print(f"📊 Model comparison results also saved for future reference.")
print(f"🚀 Now you can run 'app.py' for predictions!")

# ---------------------------------------------------------
# 7. QUICK PREDICTION TEST
# ---------------------------------------------------------
def quick_predict(symptoms_list, model, encoder, all_symptoms_list):
    """Quick prediction function for testing"""
    input_vector = np.zeros(len(all_symptoms_list))
    
    for symptom in symptoms_list:
        clean_symptom = clean_text(symptom)
        if clean_symptom in all_symptoms_list:
            index = all_symptoms_list.index(clean_symptom)
            input_vector[index] = 1
    
    prediction_index = model.predict([input_vector])[0]
    predicted_disease = encoder.inverse_transform([prediction_index])[0]
    confidence = model.predict_proba([input_vector]).max()
    
    return predicted_disease, confidence

# Test the best model with multiple symptom sets
print("\\n" + "="*80)
print("   🧪 COMPREHENSIVE PREDICTION TESTS")
print("="*80)

test_cases = [
    (['itching', 'skin_rash', 'nodal_skin_eruptions'], 'Fungal Infection Test'),
    (['chest_pain', 'vomiting', 'sweating', 'breathlessness'], 'Heart Attack Test'),
    (['continuous_sneezing', 'chills', 'fatigue', 'cough'], 'Common Cold Test'),
    (['fever', 'headache', 'nausea', 'muscle_pain'], 'General Symptoms Test')
]

for symptoms, test_name in test_cases:
    predicted_disease, confidence = quick_predict(symptoms, best_model, le, all_symptoms)
    print(f"\\n🔬 {test_name}:")
    print(f"   Symptoms: {symptoms}")
    print(f"   Prediction: {predicted_disease}")
    print(f"   Confidence: {confidence * 100:.2f}%")
    print(f"   Model Used: {best_model_name}")

print("\\n" + "="*80)
print(f"🎯 SYSTEM READY! Best Model: {best_model_name} ({best_accuracy*100:.2f}% accuracy)")
print("="*80)