from etl.data_pipeline import load_and_preprocess_data
from etl.split_data import split_data

from models.train_logistic import train_logistic
from models.train_rf import train_rf
from models.train_nb import train_nb
from models.train_svc import train_svc
from features.tfidf import build_tfidf
from evaluate.metrics import evaluate_model

import joblib

import pandas as pd
import os



def main():
    results=[]
    results_path = "outputs/reports/experiment_results.csv"
    os.makedirs(
        "outputs/models",
        exist_ok=True
    )

    os.makedirs(
        "outputs/reports",
        exist_ok=True
    )
    
    # load and preprocess data
    df = load_and_preprocess_data(
        "data/raw/News_Category_Dataset_v3.json"
    )

    # features and labels
    X = df["text"]
    y = df["category"]

    # train/test split
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # tfidf
    methods = [
    "baseline",
    "stopwords",
    "bigram"]


    models = {
        "Logistic": train_logistic,
        "RandomForest": train_rf,
        "NaiveBayes": train_nb,
        "LinearSVC": train_svc
    }

    # evaluate model
    for method in methods:

        print(f"\n======== {method} ========\n")

        X_train_tfidf, vectorizer = build_tfidf(
            X_train,
            method=method
        )

        for model_name, trainer in models.items():

            print(f"Training {model_name}")

            model = trainer(
                X_train_tfidf,
                y_train
            )

            accuracy, report, conf_matrix = evaluate_model(
                model,
                vectorizer,
                X_test,
                y_test
            )

            print(
                f"{model_name}: {accuracy:.4f}"
            )

            results.append({
                "TFIDF": method,
                "Model": model_name,
                "Accuracy": accuracy
            })

            pd.DataFrame(results).to_csv(
                results_path,
                index=False
            )

            joblib.dump(
                model,
                f"outputs/models/{method}_{model_name}.pkl"
            )

            joblib.dump(
                vectorizer,
                f"outputs/models/{method}_vectorizer.pkl"
            )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        results_path,
        index=False
    )
    results_df = pd.DataFrame(results)

    print("\n=== Final Results ===")
    print(
        results_df.sort_values(
            by="Accuracy",
            ascending=False
        )
    )

if __name__ == "__main__":
    main()
    
