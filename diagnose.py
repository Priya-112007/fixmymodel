import warnings
warnings.filterwarnings("ignore")
import pandas as pd, numpy as np, time
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from ml.error_analysis import analyze_weakness
from ml.improve import improve_dataset

df = pd.read_csv("uploads/dataset.csv")
print("Shape:", df.shape)
print("Label dist:", df["label"].value_counts().to_dict())

issues, suggestions = analyze_weakness(df)
print("Suggestions:", suggestions)
for i in issues:
    print(" -", i)

X = df.drop("label", axis=1).select_dtypes(include=["number"])
y = df["label"]
print("\nFeature count:", X.shape[1])

# Cross-val on original
lr = LogisticRegression(max_iter=1000)
cv_orig = cross_val_score(lr, X, y, cv=3, scoring="accuracy")
print(f"\nOriginal CV accuracy: {cv_orig.mean():.4f} (+/- {cv_orig.std():.4f})")

# Improve and cross-val
imp_df = improve_dataset(df, suggestions)
X_imp = imp_df.drop("label", axis=1).select_dtypes(include=["number"])
y_imp = imp_df["label"]
print("Improved shape:", imp_df.shape)
print("Improved label dist:", imp_df["label"].value_counts().to_dict())

cv_imp = cross_val_score(LogisticRegression(max_iter=1000), X_imp, y_imp, cv=3, scoring="accuracy")
print(f"Improved CV accuracy: {cv_imp.mean():.4f} (+/- {cv_imp.std():.4f})")

# Check SVM size (compare hang reason)
print(f"\nDataset size for compare: {len(X)} rows — SVM on this will be very slow" if len(X) > 5000 else f"\nSize OK: {len(X)} rows")
