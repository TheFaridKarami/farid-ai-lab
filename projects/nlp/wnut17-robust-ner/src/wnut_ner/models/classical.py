"""Classical machine learning models for WNUT17 NER."""

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn_crfsuite import CRF


def build_crf(config:dict)-> dict:
    return CRF(**config)

def build_logistic_regression(config:dict) -> Pipeline:
    return Pipeline(
        steps = [
        ("vectorizer",DictVectorizer(sparse = True)),
        ("classifier",LogisticRegression(**config))
        ]

        )