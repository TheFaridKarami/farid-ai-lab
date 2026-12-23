from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from src.config import SEED


def train_logistic_regression(X_train, y_train):
    """Train a Logistic Regression classifier."""
    model = LogisticRegression(
        max_iter=1000,
        random_state=SEED,
    )

    return model.fit(X_train, y_train)


def train_linear_svc(X_train, y_train):
    """Train a linear Support Vector Classifier."""
    model = LinearSVC(
        C=0.8,
        max_iter=1000,
        random_state=SEED,
        loss="squared_hinge",
    )

    return model.fit(X_train, y_train)


def train_naive_bayes(X_train, y_train):
    """Train a Multinomial Naive Bayes classifier."""
    model = MultinomialNB(
        alpha=0.7,
    )

    return model.fit(X_train, y_train)