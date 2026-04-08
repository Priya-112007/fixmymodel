import sqlite3
import os
import shutil
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash, send_file
from ml.train import train_model
from ml.evaluate import evaluate
from ml.error_analysis import analyze_weakness
from ml.improve import improve_dataset
from ml.compare import compare_models, MODEL_OPTIONS, ALL_MODELS
from ml.generate import generate_data

app = Flask(__name__)
app.secret_key = "fixmymodel_secret"

model = None
selected_model_name = "RandomForest"
accuracy_before = None
accuracy_after = None
weakness_suggestions = []
improved_dataset_ready = False

DATASET_PATH = "uploads/dataset.csv"
IMPROVED_PATH = "uploads/improved_dataset.csv"


def init_db():
    conn = sqlite3.connect("database.db")
    # Migrate: drop old schema if it lacks model_name column
    cols = [r[1] for r in conn.execute("PRAGMA table_info(results)").fetchall()]
    if cols and "model_name" not in cols:
        conn.execute("DROP TABLE results")
        cols = []
    if not cols:
        conn.execute("""
            CREATE TABLE results (
                id INTEGER PRIMARY KEY,
                model_name TEXT,
                dataset TEXT,
                accuracy REAL
            )""")
    conn.commit()
    conn.close()


def save_result(model_name, dataset_type, accuracy):
    conn = sqlite3.connect("database.db")
    conn.execute("INSERT INTO results (model_name, dataset, accuracy) VALUES (?,?,?)",
                 (model_name, dataset_type, accuracy))
    conn.commit()
    conn.close()


@app.route("/")
def index():
    dataset_exists = os.path.exists(DATASET_PATH)
    improved_exists = os.path.exists(IMPROVED_PATH)
    return render_template("index.html",
                           model_options=list(ALL_MODELS.keys()),
                           selected_model=selected_model_name,
                           dataset_exists=dataset_exists,
                           improved_exists=improved_exists,
                           model_trained=model is not None)


@app.route("/upload", methods=["POST"])
def upload():
    global model, accuracy_before, accuracy_after, weakness_suggestions, improved_dataset_ready
    file = request.files.get("file")
    if not file or file.filename == "":
        flash("❌ No file selected.", "error")
        return redirect(url_for("index"))

    file.save(DATASET_PATH)
    # Reset state on new upload
    model = None
    accuracy_before = None
    accuracy_after = None
    weakness_suggestions = []
    improved_dataset_ready = False
    if os.path.exists(IMPROVED_PATH):
        os.remove(IMPROVED_PATH)

    df = pd.read_csv(DATASET_PATH)
    if "label" not in df.columns:
        df = df.select_dtypes(include=["number"])
        if df.empty:
            flash("❌ Dataset has no numeric columns.", "error")
            return redirect(url_for("index"))
        last_col = df.columns[-1]
        df = df.rename(columns={last_col: "label"})
        if df["label"].nunique() > 10:
            df["label"] = pd.cut(df["label"], bins=2, labels=[0, 1]).astype(int)
        df.to_csv(DATASET_PATH, index=False)
        flash(f"✅ Uploaded! No 'label' column — used last numeric column as target.", "success")
    else:
        flash("✅ Dataset uploaded! Now select a model and train.", "success")
    return redirect(url_for("index"))


@app.route("/train", methods=["POST"])
def train():
    global model, selected_model_name, accuracy_before
    if not os.path.exists(DATASET_PATH):
        flash("❌ No dataset found. Please upload a CSV first.", "error")
        return redirect(url_for("index"))
    selected_model_name = request.form.get("model_name", "RandomForest")
    try:
        from sklearn.model_selection import train_test_split
        from sklearn.base import clone
        data = pd.read_csv(DATASET_PATH)
        X = data.drop("label", axis=1).select_dtypes(include=["number"])
        y = data["label"]
        # Cap at 50k rows for training speed
        if len(X) > 50000:
            data_s = data.sample(50000, random_state=42)
            X = data_s.drop("label", axis=1).select_dtypes(include=["number"])
            y = data_s["label"]
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
        model = train_model(X_tr, y_tr, selected_model_name)
        accuracy_before = round(model.score(X_te, y_te), 4)
        save_result(selected_model_name, "original", accuracy_before)
        flash(f"✅ {selected_model_name} trained! Test accuracy: {accuracy_before*100:.2f}%", "success")
    except Exception as e:
        flash(f"❌ Training failed: {str(e)}", "error")
    return redirect(url_for("index"))


@app.route("/weakness")
def weakness():
    if not os.path.exists(DATASET_PATH):
        flash("❌ No dataset found. Please upload first.", "error")
        return redirect(url_for("index"))
    try:
        df = pd.read_csv(DATASET_PATH)
        issues, suggestions = analyze_weakness(df)
        return render_template("weakness.html",
                               issues=issues,
                               suggestions=suggestions,
                               model_trained=model is not None)
    except Exception as e:
        flash(f"❌ Weakness analysis failed: {str(e)}", "error")
        return redirect(url_for("index"))


@app.route("/improve", methods=["POST"])
def improve():
    global model, accuracy_after, weakness_suggestions, improved_dataset_ready
    if not os.path.exists(DATASET_PATH):
        flash("❌ No dataset found.", "error")
        return redirect(url_for("index"))
    try:
        df = pd.read_csv(DATASET_PATH)
        _, suggestions = analyze_weakness(df)
        weakness_suggestions = suggestions

        improved_df = improve_dataset(df, suggestions)
        improved_df.to_csv(IMPROVED_PATH, index=False)
        improved_dataset_ready = True

        if model is not None:
            from sklearn.model_selection import train_test_split
            X_imp = improved_df.drop("label", axis=1).select_dtypes(include=["number"])
            y_imp = improved_df["label"]
            # Use train/test split for honest accuracy
            X_tr, X_te, y_tr, y_te = train_test_split(X_imp, y_imp, test_size=0.2, random_state=42)
            from sklearn.base import clone
            m_imp = clone(model)
            m_imp.fit(X_tr, y_tr)
            accuracy_after = round(m_imp.score(X_te, y_te), 4)
            model = m_imp  # update global model to improved version
            save_result(selected_model_name, "improved", accuracy_after)

        applied = ', '.join(suggestions) if suggestions else 'general cleanup'
        flash(f"✅ Dataset improved! Applied: {applied}. Download the improved CSV below.", "success")
        return redirect(url_for("index"))
    except Exception as e:
        flash(f"❌ Improvement failed: {str(e)}", "error")
        return redirect(url_for("index"))


@app.route("/download_improved")
def download_improved():
    if not os.path.exists(IMPROVED_PATH):
        flash("❌ No improved dataset available yet.", "error")
        return redirect(url_for("index"))
    return send_file(IMPROVED_PATH, as_attachment=True, download_name="improved_dataset.csv")


@app.route("/evaluate")
def evaluate_route():
    if model is None:
        flash("❌ No model trained yet.", "error")
        return redirect(url_for("index"))
    try:
        return render_template("result.html",
                               acc_before=accuracy_before,
                               acc_after=accuracy_after,
                               model_name=selected_model_name)
    except Exception as e:
        flash(f"❌ Evaluation failed: {str(e)}", "error")
        return redirect(url_for("index"))


@app.route("/view_dataset")
def view_dataset():
    if not os.path.exists(DATASET_PATH):
        flash("❌ No dataset found.", "error")
        return redirect(url_for("index"))
    
    df = pd.read_csv(DATASET_PATH)
    # Get only the first 100 rows for preview
    preview_df = df.head(100)
    
    return render_template("view_dataset.html", tables=[preview_df.to_html(classes='data', header="true", index=False)])


@app.route("/compare")
def compare():
    if not os.path.exists(DATASET_PATH):
        flash("❌ No dataset found.", "error")
        return redirect(url_for("index"))
    try:
        orig = pd.read_csv(DATASET_PATH)
        X_orig = orig.drop("label", axis=1).select_dtypes(include=["number"])
        y_orig = orig["label"]

        X_imp, y_imp = None, None
        if os.path.exists(IMPROVED_PATH):
            imp = pd.read_csv(IMPROVED_PATH)
            X_imp = imp.drop("label", axis=1).select_dtypes(include=["number"])
            y_imp = imp["label"]

        results = compare_models(X_orig, y_orig, X_imp, y_imp)
        has_improved = X_imp is not None
        return render_template("compare.html", results=results, has_improved=has_improved)
    except Exception as e:
        flash(f"❌ Comparison failed: {str(e)}", "error")
        return redirect(url_for("index"))


@app.route("/generate", methods=["GET", "POST"])
def generate():
    if request.method == "GET":
        return render_template("generate.html")

    global model, accuracy_before, accuracy_after, weakness_suggestions, improved_dataset_ready
    domain    = request.form.get("domain", "healthcare")
    columns   = request.form.get("columns", "")
    n_samples = int(request.form.get("n_samples", 1000))

    try:
        cols = generate_data(domain=domain, columns=columns, n_samples=n_samples)
        shutil.copy("uploads/generated.csv", DATASET_PATH)
        # Reset state
        model = None
        accuracy_before = None
        accuracy_after = None
        weakness_suggestions = []
        improved_dataset_ready = False
        if os.path.exists(IMPROVED_PATH):
            os.remove(IMPROVED_PATH)
        flash(f"✅ {n_samples}-row {domain} dataset generated with columns: {', '.join(cols)}. Now train a model!", "success")
        return redirect(url_for("view_dataset"))
    except Exception as e:
        flash(f"❌ Generation failed: {str(e)}", "error")
        return redirect(url_for("index"))


if __name__ == "__main__":
    init_db()
    import os
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port, debug=False)
