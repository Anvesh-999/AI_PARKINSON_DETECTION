import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os

# Paths
CSV_PATH = "data/termor/raw/ALAMEDA_PD_tremor_dataset.csv"
MODEL_PATH = "models/tremor_rf_multilabel_model.pkl"

# Load dataset
df = pd.read_csv(CSV_PATH)

# ✅ Handle NaN and infinity values
df = df.replace([np.inf, -np.inf], 0)
df = df.fillna(0)

# Features and labels
feature_cols = [col for col in df.columns if col not in [
    'start_timestamp', 'end_timestamp', 'subject_id', 
    'Kinetic_tremor', 'Postural_tremor', 'Rest_tremor']]
X = df[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
y = df[['Kinetic_tremor', 'Postural_tremor', 'Rest_tremor']].apply(pd.to_numeric, errors='coerce').fillna(0)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Multi-label classifier without SMOTE
rf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced')
multi_clf = MultiOutputClassifier(rf)
multi_clf.fit(X_train, y_train)

# Evaluation
y_pred = multi_clf.predict(X_test)
for i, label in enumerate(y_test.columns):
    print(f"\n=== {label} ===")
    print("Confusion Matrix:\n", confusion_matrix(y_test[label], y_pred[:, i]))
    print("\nClassification Report:\n", classification_report(y_test[label], y_pred[:, i]))

# Save model
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
joblib.dump(multi_clf, MODEL_PATH)
print(f"\n✅ Multi-label model saved to '{MODEL_PATH}'")
