from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

MODEL_OPTIONS = {
    "RandomForest": RandomForestClassifier(),
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "DecisionTree": DecisionTreeClassifier(),
    "GradientBoosting": GradientBoostingClassifier(),
    "KNN": KNeighborsClassifier(),
}

# SVM kept available for training but excluded from bulk compare (too slow on large data)
ALL_MODELS = {**MODEL_OPTIONS, "SVM": SVC()}


def get_model(name):
    return ALL_MODELS.get(name, RandomForestClassifier())


def compare_models(X_orig, y_orig, X_imp=None, y_imp=None, max_rows=10000):
    """Compare models using train/test split for honest accuracy.
    Caps rows to avoid SVM/KNN hanging on large datasets."""
    from sklearn.model_selection import train_test_split
    import pandas as pd

    # Sample if too large
    if len(X_orig) > max_rows:
        idx = pd.Series(range(len(X_orig))).sample(max_rows, random_state=42).values
        X_orig, y_orig = X_orig.iloc[idx], y_orig.iloc[idx]

    X_tr, X_te, y_tr, y_te = train_test_split(X_orig, y_orig, test_size=0.2, random_state=42)

    # Improved split
    X_tr_i = X_te_i = y_tr_i = y_te_i = None
    if X_imp is not None:
        if len(X_imp) > max_rows:
            idx2 = pd.Series(range(len(X_imp))).sample(max_rows, random_state=42).values
            X_imp, y_imp = X_imp.iloc[idx2], y_imp.iloc[idx2]
        X_tr_i, X_te_i, y_tr_i, y_te_i = train_test_split(X_imp, y_imp, test_size=0.2, random_state=42)

    results = {}
    for name, m in MODEL_OPTIONS.items():
        from sklearn.base import clone
        m_orig = clone(m)
        m_orig.fit(X_tr, y_tr)
        orig_acc = round(m_orig.score(X_te, y_te), 4)

        imp_acc = None
        if X_tr_i is not None:
            m_imp = clone(m)
            m_imp.fit(X_tr_i, y_tr_i)
            imp_acc = round(m_imp.score(X_te_i, y_te_i), 4)

        results[name] = {"original": orig_acc, "improved": imp_acc}
    return results
