import warnings
warnings.filterwarnings("ignore")

import pandas as pd
from ml.error_analysis import analyze_weakness
from ml.improve import improve_dataset
from ml.train import train_model
from ml.evaluate import evaluate
from ml.compare import compare_models, MODEL_OPTIONS

df = pd.read_csv("uploads/dataset.csv")
print(f"Dataset: {df.shape}, columns: {list(df.columns)}")

# EDA
issues, suggestions = analyze_weakness(df)
print("\nWeakness Issues:")
for i in issues:
    print(" -", i)
print("Suggestions:", suggestions)

# Improve
improved = improve_dataset(df, suggestions)
print(f"\nImproved dataset shape: {improved.shape}")

# Train on original
X = df.drop("label", axis=1).select_dtypes(include=["number"])
y = df["label"]
model = train_model(X, y, "RandomForest")
acc, _ = evaluate(model, X, y)
print(f"\nOriginal accuracy (RandomForest): {acc:.4f}")

# Compare all models original vs improved
X_imp = improved.drop("label", axis=1).select_dtypes(include=["number"])
y_imp = improved["label"]
results = compare_models(X, y, X_imp, y_imp)
print("\nComparison (original vs improved):")
for name, r in results.items():
    print(f"  {name}: original={r['original']:.4f}  improved={r['improved']:.4f}")
