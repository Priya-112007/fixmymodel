import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE


def improve_dataset(df, suggestions):
    """Apply targeted fixes based on weakness analysis suggestions."""
    df = df.copy()

    if "drop_duplicates" in suggestions:
        df = df.drop_duplicates()

    if "fill_missing" in suggestions:
        for col in df.columns:
            if df[col].isnull().any():
                if df[col].dtype == object:
                    df[col].fillna(df[col].mode()[0], inplace=True)
                else:
                    df[col].fillna(df[col].median(), inplace=True)

    if "drop_low_variance" in suggestions:
        X = df.drop("label", axis=1)
        low_var = [c for c in X.columns if X[c].nunique() <= 1]
        df = df.drop(columns=low_var)

    if "clip_outliers" in suggestions:
        X_cols = [c for c in df.columns if c != "label"]
        for col in df[X_cols].select_dtypes(include=[np.number]).columns:
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            df[col] = df[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    if "drop_correlated" in suggestions:
        X = df.drop("label", axis=1).select_dtypes(include=[np.number])
        corr = X.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        to_drop = [c for c in upper.columns if any(upper[c] > 0.95)]
        df = df.drop(columns=to_drop, errors="ignore")

    if "smote" in suggestions:
        sample = df.sample(min(5000, len(df)), random_state=42)
        X_s = sample.drop("label", axis=1).select_dtypes(include=[np.number])
        y_s = sample["label"]
        X_res, y_res = SMOTE().fit_resample(X_s, y_s)
        resampled = pd.DataFrame(X_res, columns=X_s.columns)
        resampled["label"] = y_res
        # Keep all non-numeric cols from original sample if any
        df = resampled

    return df
