from sklearn.linear_model import LogisticRegression


def train_logistic(X_train_tfidf, y_train):



    # Logistic Regression model
    model = LogisticRegression(
        class_weight='balanced',
        max_iter=1000
    )

    # train model
    model.fit(X_train_tfidf, y_train)

    return model