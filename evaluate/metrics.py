from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


def evaluate_model(
    model,
    vectorizer,
    X_test,
    y_test
):

    # transform test data
    X_test_tfidf = vectorizer.transform(X_test)

    # prediction
    y_pred = model.predict(X_test_tfidf)

    # metrics
    accuracy = accuracy_score(y_test, y_pred)

    report = classification_report(y_test, y_pred)

    conf_matrix = confusion_matrix(y_test, y_pred)

    return accuracy, report, conf_matrix