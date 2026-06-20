import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

os.makedirs(PROJECT_ROOT / "outputs/.matplotlib", exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "outputs/.matplotlib"))

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from etl.data_pipeline import load_and_preprocess_data
from etl.split_data import split_data


FIGURE_DIR = PROJECT_ROOT / "outputs/figures"
REPORT_DIR = PROJECT_ROOT / "outputs/reports"


def save_category_distribution(df):
    counts = df["category"].value_counts()

    plt.figure(figsize=(12, 8))
    sns.barplot(x=counts.head(20).values, y=counts.head(20).index, color="#3b82f6")
    plt.title("Top 20 News Categories")
    plt.xlabel("Number of Articles")
    plt.ylabel("Category")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "category_distribution_top20.png", dpi=200)
    plt.close()


def save_text_length_distribution(df):
    text_lengths = df["text"].str.split().str.len()

    plt.figure(figsize=(10, 6))
    sns.histplot(text_lengths, bins=60, color="#16a34a")
    plt.title("Text Length Distribution")
    plt.xlabel("Number of Words")
    plt.ylabel("Number of Articles")
    plt.xlim(0, text_lengths.quantile(0.99))
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "text_length_distribution.png", dpi=200)
    plt.close()


def save_model_comparison():
    results_path = REPORT_DIR / "experiment_results.csv"
    if not results_path.exists():
        return

    results = pd.read_csv(results_path)
    results = results.sort_values("Accuracy", ascending=False)

    plt.figure(figsize=(12, 7))
    sns.barplot(data=results, x="Accuracy", y="Model", hue="TFIDF")
    plt.title("Model Accuracy Comparison")
    plt.xlabel("Accuracy")
    plt.ylabel("Model")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "model_accuracy_comparison.png", dpi=200)
    plt.close()


def save_confusion_matrix(y_test, y_pred, labels, output_name):
    cm = confusion_matrix(y_test, y_pred, labels=labels, normalize="true")

    plt.figure(figsize=(14, 12))
    sns.heatmap(
        cm,
        xticklabels=labels,
        yticklabels=labels,
        cmap="Blues",
        vmin=0,
        vmax=1,
        square=True,
        cbar_kws={"label": "Recall-normalized score"},
    )
    plt.title("Normalized Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / output_name, dpi=200)
    plt.close()


def evaluate_saved_model(df, model_path, vectorizer_path):
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)

    X = df["text"]
    y = df["category"]
    _, X_test, _, y_test = split_data(X, y)

    X_test_tfidf = vectorizer.transform(X_test)
    y_pred = model.predict(X_test_tfidf)

    report = classification_report(y_test, y_pred)
    report_path = REPORT_DIR / f"{Path(model_path).stem}_classification_report.txt"
    report_path.write_text(report)

    all_labels = sorted(y.unique())
    save_confusion_matrix(
        y_test,
        y_pred,
        all_labels,
        f"{Path(model_path).stem}_confusion_matrix_all_categories.png",
    )

    top_labels = df["category"].value_counts().head(15).index.tolist()
    save_confusion_matrix(
        y_test,
        y_pred,
        top_labels,
        f"{Path(model_path).stem}_confusion_matrix_top15_categories.png",
    )


def main():
    parser = argparse.ArgumentParser(description="Generate Day 11 project visualizations.")
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data/raw/News_Category_Dataset_v3.json"),
        help="Path to the raw JSONL news dataset.",
    )
    parser.add_argument(
        "--model",
        default=str(PROJECT_ROOT / "outputs/models/stopwords_LinearSVC.pkl"),
        help="Path to a trained model .pkl file.",
    )
    parser.add_argument(
        "--vectorizer",
        default=str(PROJECT_ROOT / "outputs/models/stopwords_vectorizer.pkl"),
        help="Path to the matching TF-IDF vectorizer .pkl file.",
    )
    args = parser.parse_args()

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_and_preprocess_data(args.data)
    df = df.dropna(subset=["text", "category"])

    save_category_distribution(df)
    save_text_length_distribution(df)
    save_model_comparison()

    if Path(args.model).exists() and Path(args.vectorizer).exists():
        evaluate_saved_model(df, args.model, args.vectorizer)
    else:
        print("Model or vectorizer file not found. Skipping confusion matrix.")

    print(f"Figures saved to {FIGURE_DIR}")
    print(f"Reports saved to {REPORT_DIR}")


if __name__ == "__main__":
    main()
