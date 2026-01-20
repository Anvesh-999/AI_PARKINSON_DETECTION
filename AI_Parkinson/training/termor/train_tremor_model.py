import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# 1️⃣ Load dataset
CSV_PATH = "data/termor/raw/ALAMEDA_PD_tremor_dataset.csv"
df = pd.read_csv(CSV_PATH)

# 2️⃣ Select features and labels
# Drop timestamps and subject ID
feature_cols = df.columns.difference(['start_timestamp', 'end_timestamp', 'subject_id', 'Kinetic_tremor', 'Postural_tremor', 'Rest_tremor'])
X = df[feature_cols]

# Choose label to predict, e.g., 'Kinetic_tremor'
y = df['Kinetic_tremor']

# 3️⃣ Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4️⃣ Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

# 5️⃣ Train model
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# 6️⃣ Evaluate model
y_pred = clf.predict(X_test)
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 7️⃣ Save model for later use
import joblib
joblib.dump(clf, "models/tremor_rf_model.pkl")
print("\n✅ Model saved to 'models/tremor_rf_model.pkl'")
