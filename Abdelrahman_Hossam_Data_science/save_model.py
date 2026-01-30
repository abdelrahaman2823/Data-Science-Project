"""
Run this script to train and save the model from your notebook's approach.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# Load data
data = pd.read_csv(r"D:\new\OneDrive\Desktop\Data science Project\Data science 7\Data_science3\Liver Patient Dataset (LPD)_train.csv", encoding='latin1')

# Preprocess (same as notebook)
data['Gender of the patient'] = data['Gender of the patient'].replace({'Male': 1, 'Female': 0})
data.columns = data.columns.str.strip()

nan_cols = [
    'Age of the patient', 'Gender of the patient', 'Total Bilirubin',
    'Direct Bilirubin', 'Alkphos Alkaline Phosphotase',
    'Sgpt Alamine Aminotransferase', 'Sgot Aspartate Aminotransferase',
    'Total Protiens', 'ALB Albumin', 'A/G Ratio Albumin and Globulin Ratio'
]
for col in nan_cols:
    data[col] = data[col].fillna(data[col].median())

# Split
X = data.drop(columns=['Result'])
y = data['Result']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Train Random Forest (same as notebook)
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)

# Save model and scaler
joblib.dump(rf, 'liver_model.pkl')
joblib.dump(scaler, 'liver_scaler.pkl')
print("Model and scaler saved successfully!")
