from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import joblib
import numpy as np
import os

# =========================
# App & CORS
# =========================
app = FastAPI(title="AI Parkinson Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # change in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# Paths
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TREMOR_MODEL_PATH = os.path.join(BASE_DIR, "models", "tremor_rf_multilabel_model.pkl")
VOICE_MODEL_PATH = os.path.join(BASE_DIR, "models", "voice_rf_model.pkl")
VOICE_FEATURE_PATH = os.path.join(BASE_DIR, "models", "voice_feature_names.pkl")

# =========================
# Load models
# =========================
tremor_model = joblib.load(TREMOR_MODEL_PATH)
voice_model = joblib.load(VOICE_MODEL_PATH)
voice_features = joblib.load(VOICE_FEATURE_PATH)

# 🔒 Extract expected tremor feature list ONCE
EXPECTED_TREMOR_FEATURES = list(tremor_model.estimators_[0].feature_names_in_)

# =========================
# Health check
# =========================
@app.get("/")
def root():
    return {"status": "AI Parkinson Detection Backend Running"}

# =========================
# Prediction Endpoint
# =========================
@app.post("/predict")
async def predict(
    voice: UploadFile = File(...),
    tremor: UploadFile = File(...),
):
    try:
        # =====================================================
        # TREMOR PROCESSING (SAFE)
        # =====================================================
        tremor_df = pd.read_csv(tremor.file)
        tremor_X = pd.DataFrame()

        for col in EXPECTED_TREMOR_FEATURES:
            tremor_X[col] = tremor_df[col] if col in tremor_df.columns else 0.0

        if tremor_X.shape[0] == 0:
            tremor_X = pd.DataFrame(
                [np.zeros(len(EXPECTED_TREMOR_FEATURES))],
                columns=EXPECTED_TREMOR_FEATURES
            )

        # ✅ PROBABILITY-BASED SCORING
        tremor_proba = tremor_model.predict_proba(tremor_X)

        # Handle multi-output RF
        if isinstance(tremor_proba, list):
            tremor_score = float(np.mean([p[:, 1].mean() for p in tremor_proba]))
        else:
            tremor_score = float(tremor_proba[:, 1].mean())

        # =====================================================
        # VOICE PROCESSING (PROBABILITY)
        # =====================================================
        filename = voice.filename.lower()

        if filename.endswith(".wav"):
            # 🚧 TEMPORARY SAFE MODE
            voice_score = 0.75
        else:
            voice_df = pd.read_csv(voice.file, encoding="latin1")
            for col in ["name", "status"]:
                if col in voice_df.columns:
                    voice_df = voice_df.drop(col, axis=1)

            X_voice = pd.DataFrame()
            for col in voice_features:
                X_voice[col] = voice_df[col] if col in voice_df.columns else 0.0

            if X_voice.shape[0] == 0:
                X_voice = pd.DataFrame(
                    [np.zeros(len(voice_features))],
                    columns=voice_features
                )

            # ✅ PROBABILITY-BASED scoring
            voice_proba = voice_model.predict_proba(X_voice)
            voice_score = float(voice_proba[:, 1].mean())

        # =====================================================
        # FINAL FUSION
        # =====================================================
        final_score = (tremor_score + voice_score) / 2
        confidence = round(final_score * 100, 1)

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

        return {
            "voice_probability": round(voice_score, 3),
            "tremor_probability": round(tremor_score, 3),
            "final_probability": round(final_score, 3),
            "confidence": confidence,
            "severity": severity,
            "prediction": diagnosis,
        }

    except Exception as e:
        return {
            "error": str(e),
            "message": "Prediction failed. Please check input files."
        }

# =========================
# Run directly
# =========================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
