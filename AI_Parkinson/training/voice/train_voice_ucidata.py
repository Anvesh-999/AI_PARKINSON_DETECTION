import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import joblib
import os

# Paths
CSV_PATH = "data/voice/parkinsons.data"
MODEL_PATH = "models/voice_rf_model.pkl"

# Load dataset
df = pd.read_csv(CSV_PATH)

# Features and label
# 'status' is the target (0=healthy, 1=Parkinson's), 'name' is just patient ID
X = df.drop(['name', 'status'], axis=1)
y = df['status']

print("Dataset shape:", df.shape)
print("Feature shape:", X.shape)
print("Label shape:", y.shape)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

# Handle imbalance
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
print("After SMOTE - X_train_res shape:", X_train_res.shape)
print("After SMOTE - y_train_res shape:", y_train_res.shape)

# Train RandomForest
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train_res, y_train_res)

feature_names = X_train.columns.tolist()
joblib.dump(feature_names, "models/voice_feature_names.pkl")

# Evaluate
y_pred = rf.predict(X_test)
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Save model
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
joblib.dump(rf, MODEL_PATH)
print(f"\n✅ Voice model saved to '{MODEL_PATH}'")
