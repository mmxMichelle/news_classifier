from sklearn.ensemble import RandomForestClassifier


def train_rf(X_train_tfidf, y_train):

    # Random Forest model
    model = RandomForestClassifier(
        n_estimators=100,  # number of trees
        max_depth=20,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1
    )

    # train model
    model.fit(X_train_tfidf, y_train)

    return model