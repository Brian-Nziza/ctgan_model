import random
import numpy as np
import torch

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)




import pandas as pd
import numpy as np
from ctgan import CTGAN
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split

# ── 1. LOAD AND CLEAN DATA ────────────────────────────────────────────────────
df = pd.read_csv('processed.cleveland.data', header=None)
df.columns = [
    'age', 'gender', 'chestPainType', 'restingBP',
    'cholesterol', 'fastingBS', 'restingECG', 'maxHeartRate',
    'exerciseAngina', 'stDepression', 'stSlope',
    'numVessels', 'thalassemia', 'diagnosis'
]

# Replace ? with NaN, then force every column to numeric
df = df.replace('?', np.nan)
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Drop rows with any NaN
df = df.dropna()
df = df.reset_index(drop=True)

# Binarize diagnosis
df['diagnosis'] = (df['diagnosis'] > 0).astype(int)

print("=== REAL DATA STATS (paste into Table II) ===")
print(df[['age','cholesterol','restingBP',
          'maxHeartRate','stDepression']].describe().round(2))

print("\n=== REAL diagnosis split ===")
print(df['diagnosis'].value_counts())

print("\n=== REAL gender split ===")
print(df['gender'].value_counts())

# ── 2. TRAIN CTGAN ────────────────────────────────────────────────────────────
discrete_cols = [
    'gender', 'chestPainType', 'fastingBS', 'restingECG',
    'exerciseAngina', 'stSlope', 'thalassemia', 'diagnosis'
]

print("\nTraining CTGAN... (this takes a few minutes)")
model = CTGAN(epochs=500, batch_size=50, pac=5, verbose=True)
model.fit(df, discrete_cols)
synthetic_df = model.sample(1000)

print("\n=== SYNTHETIC DATA STATS (paste into Table II) ===")
print(synthetic_df[['age','cholesterol','restingBP',
                     'maxHeartRate','stDepression']].describe().round(2))

print("\n=== SYNTHETIC diagnosis split ===")
print(synthetic_df['diagnosis'].value_counts())

print("\n=== SYNTHETIC gender split ===")
print(synthetic_df['gender'].value_counts())

# ── 3. OCL CONFORMANCE CHECK ──────────────────────────────────────────────────
violations = {
    'age': 0, 'cholesterol': 0, 'restingBP': 0,
    'maxHR': 0, 'gender': 0, 'diagnosis': 0
}

for _, row in synthetic_df.iterrows():
    if not (0 < row['age'] < 120):        violations['age'] += 1
    if not (0 < row['cholesterol'] < 600): violations['cholesterol'] += 1
    if not (0 < row['restingBP'] < 250):   violations['restingBP'] += 1
    if not (0 < row['maxHeartRate'] < 220): violations['maxHR'] += 1
    if row['gender'] not in [0, 1]:        violations['gender'] += 1
    if row['diagnosis'] not in [0, 1]:     violations['diagnosis'] += 1

total = len(synthetic_df)
print("\n=== OCL CONFORMANCE (paste into Table I) ===")
for attr, count in violations.items():
    print(f"  {attr}: {count} violations ({100*count/total:.1f}%)")
total_v = sum(violations.values())
print(f"\n  Overall conformance: "
      f"{100*(total-total_v)/total:.1f}% ({total-total_v}/{total})")

# ── 4. TSTR ───────────────────────────────────────────────────────────────────
X = df.drop('diagnosis', axis=1)
y = df['diagnosis']
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42)

X_s = synthetic_df.drop('diagnosis', axis=1)
y_s = synthetic_df['diagnosis']
clf_s = RandomForestClassifier(random_state=42)
clf_s.fit(X_s, y_s)
tstr = balanced_accuracy_score(y_te, clf_s.predict(X_te))

clf_r = RandomForestClassifier(random_state=42)
clf_r.fit(X_tr, y_tr)
base = balanced_accuracy_score(y_te, clf_r.predict(X_te))

print("\n=== TSTR RESULTS (paste into Table III) ===")
print(f"  Real data baseline:    {base:.3f}")
print(f"  Synthetic (with OCL):  {tstr:.3f}")
print(f"  Utility retention:     {100*tstr/base:.1f}%")
print("\n=== ALL DONE ===")
# ── Generate XMI output file ──────────────────────────────────────────────────
import xml.etree.ElementTree as ET
from xml.dom import minidom

root = ET.Element("xmi:XMI")
root.set("xmi:version", "2.0")
root.set("xmlns:xmi", "http://www.omg.org/XMI")
root.set("xmlns:Clinical", "http://www.example.org/ClinicalMonitoring")

for _, row in synthetic_df.head(10).iterrows():
    patient = ET.SubElement(root, "Clinical:Patient")
    patient.set("age", str(round(row['age'])))
    patient.set("gender", str(int(row['gender'])))
    patient.set("cholesterol", str(round(row['cholesterol'], 1)))
    patient.set("restingBP", str(round(row['restingBP'], 1)))
    patient.set("maxHeartRate", str(round(row['maxHeartRate'], 1)))
    patient.set("diagnosis", str(int(row['diagnosis'])))

# Pretty print and save
xmlstr = minidom.parseString(
    ET.tostring(root, encoding='unicode')
).toprettyxml(indent="  ")

with open("output_model.xmi", "w", encoding="utf-8") as f:
    f.write(xmlstr)

print("\n=== XMI FILE GENERATED: output_model.xmi ===")
