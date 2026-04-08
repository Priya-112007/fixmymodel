import pandas as pd
import numpy as np

DOMAIN_TEMPLATES = {
    "healthcare": {
        "columns": ["age", "bmi", "blood_pressure", "glucose", "insulin", "cholesterol"],
        "ranges":  [(20,80),(15,45),(60,140),(70,200),(10,300),(100,300)],
        "label_fn": lambda df: ((df["glucose"] > 140) | (df["bmi"] > 30)).astype(int)
    },
    "finance": {
        "columns": ["income", "loan_amount", "credit_score", "debt_ratio", "employment_years", "num_accounts"],
        "ranges":  [(20000,150000),(1000,50000),(300,850),(0,1),(0,30),(1,20)],
        "label_fn": lambda df: (df["credit_score"] < 600).astype(int)
    },
    "hr": {
        "columns": ["age", "years_experience", "salary", "num_projects", "hours_per_week", "satisfaction_score"],
        "ranges":  [(22,60),(0,35),(30000,200000),(1,20),(30,80),(1,10)],
        "label_fn": lambda df: (df["satisfaction_score"] < 5).astype(int)
    },
    "ecommerce": {
        "columns": ["session_duration", "pages_visited", "items_in_cart", "discount_used", "previous_purchases", "time_on_site"],
        "ranges":  [(1,60),(1,30),(0,15),(0,1),(0,50),(1,120)],
        "label_fn": lambda df: (df["items_in_cart"] > 3).astype(int)
    },
    "education": {
        "columns": ["study_hours", "attendance", "assignments_done", "prev_score", "sleep_hours", "extracurricular"],
        "ranges":  [(0,12),(50,100),(0,20),(0,100),(4,10),(0,5)],
        "label_fn": lambda df: (df["prev_score"] >= 60).astype(int)
    },
    "custom": None
}


def generate_data(domain="healthcare", columns=None, n_samples=1000):
    """Generate a domain-specific or fully custom dataset."""
    np.random.seed(42)

    if domain == "custom" and columns:
        col_list = [c.strip() for c in columns.split(",") if c.strip()]
        if not col_list:
            col_list = ["feature_1", "feature_2", "feature_3"]
        df = pd.DataFrame(
            np.random.randn(n_samples, len(col_list)),
            columns=col_list
        )
        # Simple label: above-median sum
        df["label"] = (df.sum(axis=1) > df.sum(axis=1).median()).astype(int)

    else:
        template = DOMAIN_TEMPLATES.get(domain, DOMAIN_TEMPLATES["healthcare"])
        data = {}
        for col, (lo, hi) in zip(template["columns"], template["ranges"]):
            if isinstance(lo, float) or isinstance(hi, float) or (hi - lo) <= 1:
                data[col] = np.round(np.random.uniform(lo, hi, n_samples), 2)
            else:
                data[col] = np.random.randint(lo, hi + 1, n_samples)
        df = pd.DataFrame(data)
        df["label"] = template["label_fn"](df)

    df.to_csv("uploads/generated.csv", index=False)
    return list(df.columns[:-1])  # return feature column names (excluding label)
