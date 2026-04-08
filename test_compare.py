import warnings
warnings.filterwarnings("ignore")
import pandas as pd, time
from ml.compare import compare_models

orig = pd.read_csv("uploads/dataset.csv")
X_orig = orig.drop("label", axis=1).select_dtypes(include=["number"])
y_orig = orig["label"]

imp = pd.read_csv("uploads/improved_dataset.csv") if __import__("os").path.exists("uploads/improved_dataset.csv") else None

t = time.time()
if imp is not None:
    X_imp = imp.drop("label", axis=1).select_dtypes(include=["number"])
    y_imp = imp["label"]
    results = compare_models(X_orig, y_orig, X_imp, y_imp)
else:
    results = compare_models(X_orig, y_orig)

print(f"Compare done in {time.time()-t:.1f}s")
for name, r in results.items():
    print(f"  {name}: original={r['original']:.4f}  improved={r['improved']}")
