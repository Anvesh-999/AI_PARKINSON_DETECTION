import pandas as pd

CSV_PATH = 'data/termor/raw/ALAMEDA_PD_tremor_dataset.csv'


df = pd.read_csv(CSV_PATH)

print("\n📊 Dataset shape:", df.shape)
print("\n📄 Columns:")
print(df.columns.tolist())
print("\n🔍 First 5 rows:")
print(df.head())
print("\n🏷 Label value counts (if exists):")

for col in df.columns:
    if df[col].nunique() <= 5:
        print(col, df[col].value_counts())
