import pandas as pd
import numpy as np


def analyze_weakness(df):
    """Full EDA-based weakness detection on the dataset."""
    issues = []
    suggestions = []

    y = df["label"]
    X = df.drop("label", axis=1)

    # 1. Missing values
    missing = df.isnull().sum()
    missing_cols = missing[missing > 0]
    if not missing_cols.empty:
        for col, cnt in missing_cols.items():
            pct = round(cnt / len(df) * 100, 1)
            issues.append(f"Missing values in '{col}': {cnt} rows ({pct}%)")
        suggestions.append("fill_missing")

    # 2. Class imbalance
    counts = y.value_counts()
    majority = counts.iloc[0]
    minority = counts.iloc[-1]
    imbalance_ratio = round(majority / minority, 2)
    if imbalance_ratio > 1.5:
        issues.append(
            f"Class imbalance detected — ratio {imbalance_ratio}:1 "
            f"({counts.to_dict()})"
        )
        suggestions.append("smote")

    # 3. Duplicate rows
    dupes = df.duplicated().sum()
    if dupes > 0:
        issues.append(f"Duplicate rows: {dupes} ({round(dupes/len(df)*100,1)}%)")
        suggestions.append("drop_duplicates")

    # 4. Low-variance / constant features
    low_var = [c for c in X.columns if X[c].nunique() <= 1]
    if low_var:
        issues.append(f"Constant/zero-variance features: {low_var}")
        suggestions.append("drop_low_variance")

    # 5. Outliers (IQR method, flag columns with >5% outliers)
    outlier_cols = []
    for col in X.select_dtypes(include=[np.number]).columns:
        q1, q3 = X[col].quantile(0.25), X[col].quantile(0.75)
        iqr = q3 - q1
        n_out = ((X[col] < q1 - 1.5 * iqr) | (X[col] > q3 + 1.5 * iqr)).sum()
        if n_out / len(X) > 0.05:
            outlier_cols.append(f"{col} ({n_out} outliers)")
    if outlier_cols:
        issues.append(f"Significant outliers in: {', '.join(outlier_cols)}")
        suggestions.append("clip_outliers")

    # 6. Highly correlated features (>0.95)
    num_df = X.select_dtypes(include=[np.number])
    if num_df.shape[1] > 1:
        corr = num_df.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        high_corr = [(c, r, round(upper.loc[r, c], 2))
                     for c in upper.columns for r in upper.index
                     if pd.notna(upper.loc[r, c]) and upper.loc[r, c] > 0.95]
        if high_corr:
            pairs = [f"'{a}' & '{b}' ({v})" for a, b, v in high_corr[:3]]
            issues.append(f"Highly correlated feature pairs: {'; '.join(pairs)}")
            suggestions.append("drop_correlated")

    if not issues:
        issues.append("No significant weaknesses detected in the dataset.")

    return issues, list(dict.fromkeys(suggestions))  # deduplicated
