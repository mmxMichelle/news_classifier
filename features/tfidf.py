from sklearn.feature_extraction.text import TfidfVectorizer

def build_tfidf(X_train,method='baseline'):
    if method == "baseline":
        vectorizer = TfidfVectorizer()

    elif method == "stopwords":
        vectorizer = TfidfVectorizer(
            stop_words="english"
        )

    elif method == "bigram":
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1,2),
            max_features=50000
        )

    X_train_tfidf = vectorizer.fit_transform(X_train)

    return X_train_tfidf, vectorizer
