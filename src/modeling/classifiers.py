"""CPU classifiers that score the same price candidates."""

from catboost import CatBoostClassifier
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler

from .features import Features

SEED = 42


def feature_matrix(columns, *, fitting: bool):
    """Fit encoders only on training data and keep column order fixed for prediction."""
    blocks = [
        encoder.fit_transform(values) if fitting else encoder.transform(values)
        for encoder, values in columns
    ]
    return hstack(blocks, format="csr")


class TextModel:
    def __init__(self) -> None:
        self.structured = make_pipeline(DictVectorizer(), MaxAbsScaler())
        self.words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=35_000)
        self.characters = TfidfVectorizer(
            analyzer="char", ngram_range=(3, 5), min_df=3, max_features=65_000
        )
        self.history_words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30_000)
        self.classifier = LogisticRegression(solver="lbfgs", max_iter=1_000, random_state=SEED)

    def _matrix(self, features: list[Features], *, fitting: bool):
        contexts = [item.context for item in features]
        structured = [item.structured for item in features]
        columns = (
            (self.structured, structured),
            (self.words, contexts),
            (self.characters, contexts),
            (self.history_words, [item.history for item in features]),
        )
        return feature_matrix(columns, fitting=fitting)

    def fit(self, features: list[Features], labels: list[int]) -> None:
        self.classifier.fit(self._matrix(features, fitting=True), labels)

    def predict(self, features: list[Features]) -> list[float]:
        if not features:
            return []
        return self.classifier.predict_proba(self._matrix(features, fitting=False))[:, 1].tolist()


class CatBoostModel:
    def __init__(self) -> None:
        self.classifier = CatBoostClassifier(
            iterations=500,
            depth=6,
            learning_rate=0.1,
            loss_function="Logloss",
            random_seed=SEED,
            thread_count=4,
            task_type="CPU",
            verbose=False,
            allow_writing_files=False,
        )

    def fit(self, features: list[Features], labels: list[int]) -> None:
        categorical = [
            index
            for index, value in enumerate(features[0].structured.values())
            if isinstance(value, str)
        ]
        matrix = [list(item.structured.values()) for item in features]
        self.classifier.fit(matrix, labels, cat_features=categorical)

    def predict(self, features: list[Features]) -> list[float]:
        if not features:
            return []
        matrix = [list(item.structured.values()) for item in features]
        return self.classifier.predict_proba(matrix, thread_count=4)[:, 1].tolist()
