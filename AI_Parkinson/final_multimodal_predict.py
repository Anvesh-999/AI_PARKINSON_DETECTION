import pandas as pd
import joblib
import numpy as np

# =========================
# Paths
# =========================
TREMOR_MODEL_PATH = "models/tremor_rf_multilabel_model.pkl"
VOICE_MODEL_PATH = "models/voice_rf_model.pkl"
VOICE_FEATURE_PATH = "models/voice_feature_names.pkl"

TREMOR_DATA_PATH = "data/termor/new_tremor_data.csv"
VOICE_DATA_PATH = "data/voice/parkinsons.data"

# =========================
# Load models
# =========================
tremor_model = joblib.load(TREMOR_MODEL_PATH)
voice_model = joblib.load(VOICE_MODEL_PATH)
voice_features = joblib.load(VOICE_FEATURE_PATH)

# =========================
# ---- TREMOR ----
# =========================
tremor_df = pd.read_csv(TREMOR_DATA_PATH)

# Align tremor features
if hasattr(tremor_model.estimators_[0], "feature_names_in_"):
    tremor_X = tremor_df[tremor_model.estimators_[0].feature_names_in_]
else:
    tremor_X = tremor_df.select_dtypes(include=[np.number])

tremor_pred = tremor_model.predict(tremor_X)
tremor_score = np.mean(tremor_pred)

# =========================
# ---- VOICE ----
# =========================
voice_df = pd.read_csv(VOICE_DATA_PATH)

X_voice = voice_df.drop(['name', 'status'], axis=1)
X_voice = X_voice[voice_features]   # strict alignment

voice_pred = voice_model.predict(X_voice)
voice_score = np.mean(voice_pred)

# =========================
# ---- FINAL DECISION ----
# =========================
final_score = (tremor_score + voice_score) / 2

print("\n===== MULTI-MODAL PARKINSON DETECTION =====")

print(f"Tremor Score : {tremor_score:.2f}")
print(f"Voice Score  : {voice_score:.2f}")
print(f"Final Score  : {final_score:.2f}")

# Confidence percentage
confidence = final_score * 100

# Severity & Diagnosis
if final_score < 0.40:
    severity = "Low"
    diagnosis = "Healthy"
elif final_score < 0.60:
    severity = "Mild"
    diagnosis = "Borderline – Clinical Review Recommended"
elif final_score < 0.80:
    severity = "Moderate"
    diagnosis = "Parkinson’s Likely"
else:
    severity = "Severe"
    diagnosis = "Parkinson’s Detected"

print(f"Confidence   : {confidence:.1f}%")
print(f"Severity     : {severity}")
print(f"Diagnosis    : {diagnosis}")
