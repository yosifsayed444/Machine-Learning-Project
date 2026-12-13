"""Export trained Part C Arabic Text Classification pipelines to `part_d_gui/saved_models/part_c/`.

Mirrors `part_c_text/notebook/arabic_text_classification_en_updated.ipynb` without
modifying any files in `part_c_text/`.
"""

from pathlib import Path
import joblib
import nltk
import pandas as pd
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from part_c_cleaner import ArabicTextCleaner, DIACRITICS_RE, clean_arabic_text, normalize_arabic

RANDOM_STATE = 42


def load_normalized_stopwords() -> set[str]:
    try:
        raw_sw = stopwords.words("arabic")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        raw_sw = stopwords.words("arabic")
    return {normalize_arabic(DIACRITICS_RE.sub("", w)) for w in raw_sw}


def tune_model(model_class, X_train, y_train, X_val, y_val, param_C, class_weights, **fixed_params):
    rows = []
    for cw in class_weights:
        for c in param_C:
            model = model_class(C=c, class_weight=cw, **fixed_params)
            model.fit(X_train, y_train)
            val_pred = model.predict(X_val)
            rows.append({
                "C": c,
                "class_weight": str(cw),
                "val_accuracy": accuracy_score(y_val, val_pred),
                "val_macro_f1": f1_score(y_val, val_pred, average="macro"),
            })
    return pd.DataFrame(rows)


def main():
    repo_root = Path(__file__).resolve().parent.parent
    raw_csv = repo_root / "part_c_text" / "data" / "raw" / "random_articles.csv"
    if not raw_csv.exists():
        raise FileNotFoundError(f"Part C dataset not found: {raw_csv}")

    out_dir = Path(__file__).resolve().parent / "saved_models" / "part_c"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading Part C dataset:", raw_csv)
    df = pd.read_csv(raw_csv, encoding="utf-8")[["text", "label"]].dropna()
    df = df[df["text"].astype(str).str.strip() != ""]
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    df = df.rename(columns={"text": "Text", "label": "Category"})

    sw_set = load_normalized_stopwords()
    print(f"Loaded {len(sw_set)} normalized Arabic stopwords.")

    df["Clean Text"] = [clean_arabic_text(t, sw_set) for t in df["Text"]]
    df = df[df["Clean Text"].str.strip() != ""]
    df = df.drop_duplicates(subset="Clean Text").reset_index(drop=True)
    print(f"Cleaned dataset shape: {df.shape}")

    X_train_text, X_temp_text, y_train, y_temp = train_test_split(
        df["Clean Text"], df["Category"], test_size=0.30, random_state=RANDOM_STATE, stratify=df["Category"]
    )
    X_val_text, X_test_text, y_val, y_test = train_test_split(
        X_temp_text, y_temp, test_size=0.50, random_state=RANDOM_STATE, stratify=y_temp
    )

    vectorizer = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X_train = vectorizer.fit_transform(X_train_text)
    X_val = vectorizer.transform(X_val_text)
    X_test = vectorizer.transform(X_test_text)
    print(f"TF-IDF vocabulary size: {len(vectorizer.vocabulary_):,}")

    # Tune Logistic Regression
    lr_tuning = tune_model(
        LogisticRegression, X_train, y_train, X_val, y_val,
        param_C=[0.1, 1, 10, 100, 1000], class_weights=[None, "balanced"],
        max_iter=1000, random_state=RANDOM_STATE,
    )
    best_lr = lr_tuning.sort_values("val_macro_f1", ascending=False).iloc[0]
    lr_cw = None if best_lr["class_weight"] == "None" else best_lr["class_weight"]
    lr_params = {"C": float(best_lr["C"]), "class_weight": lr_cw}

    # Tune Linear SVM
    svm_tuning = tune_model(
        LinearSVC, X_train, y_train, X_val, y_val,
        param_C=[0.01, 0.1, 1, 10], class_weights=[None, "balanced"],
        max_iter=5000, random_state=RANDOM_STATE,
    )
    best_svm = svm_tuning.sort_values("val_macro_f1", ascending=False).iloc[0]
    svm_cw = None if best_svm["class_weight"] == "None" else best_svm["class_weight"]
    svm_params = {"C": float(best_svm["C"]), "class_weight": svm_cw}

    # Train final models
    logistic_model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, **lr_params)
    logistic_model.fit(X_train, y_train)
    lr_pred = logistic_model.predict(X_test)

    svm_model = LinearSVC(max_iter=5000, random_state=RANDOM_STATE, **svm_params)
    svm_model.fit(X_train, y_train)
    svm_pred = svm_model.predict(X_test)

    classes = sorted(df["Category"].unique())

    def per_class_f1(y_true, pred):
        rep = classification_report(y_true, pred, output_dict=True)
        return {f"f1_{c}": round(rep[c]["f1-score"], 4) for c in classes}

    results = pd.DataFrame([
        {
            "model": "Logistic Regression",
            "best_params": str(lr_params),
            "val_macro_f1": round(float(best_lr["val_macro_f1"]), 4),
            "test_accuracy": round(float(accuracy_score(y_test, lr_pred)), 4),
            "test_macro_f1": round(float(f1_score(y_test, lr_pred, average="macro")), 4),
            **per_class_f1(y_test, lr_pred),
        },
        {
            "model": "Linear SVM",
            "best_params": str(svm_params),
            "val_macro_f1": round(float(best_svm["val_macro_f1"]), 4),
            "test_accuracy": round(float(accuracy_score(y_test, svm_pred)), 4),
            "test_macro_f1": round(float(f1_score(y_test, svm_pred, average="macro")), 4),
            **per_class_f1(y_test, svm_pred),
        },
    ])
    results.to_csv(out_dir / "model_metrics.csv", index=False)

    cleaner = ArabicTextCleaner(stopwords_set=sw_set)
    lr_pipeline = Pipeline([("clean", cleaner), ("tfidf", vectorizer), ("clf", logistic_model)])
    svm_pipeline = Pipeline([("clean", cleaner), ("tfidf", vectorizer), ("clf", svm_model)])

    joblib.dump(lr_pipeline, out_dir / "arabic_text_lr_pipeline.joblib")
    joblib.dump(svm_pipeline, out_dir / "arabic_text_svm_pipeline.joblib")

    print("Part C models saved to:", out_dir)
    print(results[["model", "best_params", "test_accuracy", "test_macro_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
