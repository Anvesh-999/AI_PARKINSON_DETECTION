import pandas as pd
import joblib

# Paths
MODEL_PATH = "models/voice_rf_model.pkl"
FEATURE_PATH = "models/voice_feature_names.pkl"
DATA_PATH = "data/voice/parkinsons.data"

# Load model and feature names
model = joblib.load(MODEL_PATH)
feature_names = joblib.load(FEATURE_PATH)

# Load data
df = pd.read_csv(DATA_PATH)

# Drop non-feature columns
X = df.drop(['name', 'status'], axis=1)

# Ensure feature order matches training
X = X[feature_names]

# Predict
predictions = model.predict(X)

# Output
df['prediction'] = predictions
df['prediction_label'] = df['prediction'].map({0: 'Healthy', 1: 'Parkinson'})

print(df[['name', 'prediction_label']].head())
