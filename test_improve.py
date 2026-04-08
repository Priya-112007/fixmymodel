import pandas as pd, traceback
from imblearn.over_sampling import SMOTE
from ml.train import train_model
from ml.evaluate import evaluate

df = pd.read_csv('uploads/dataset.csv')
X = df.drop('label', axis=1)
y = df['label']

model = train_model(X, y)
print("Train OK")

try:
    X_new, y_new = SMOTE().fit_resample(X, y)
    print("SMOTE OK")
    model.fit(X_new, y_new)
    print("Refit OK")
    acc, preds = evaluate(model, X, y)
    print("Evaluate OK, acc:", acc)
    print("preds type:", type(preds), "sample:", preds[:3])
except Exception:
    traceback.print_exc()
