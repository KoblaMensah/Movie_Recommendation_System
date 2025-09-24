import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import joblib
from pathlib import Path

class ContentRecommender:
    def __init__(self):
        self.vectorizer = None
        self.tfidf = None
        self.movies = None

    def fit(self, movies: pd.DataFrame, text_col="genres"):
        self.movies = movies.reset_index(drop=True).copy()
        self.vectorizer = TfidfVectorizer(token_pattern=r"[^|]+")
        self.tfidf = self.vectorizer.fit_transform(self.movies[text_col].fillna(""))
        return self

    def similar_to_title(self, title: str, k: int = 10) -> pd.DataFrame:
        i = self.movies.index[self.movies["title"].str.lower() == title.lower()]
        if len(i) == 0:
            return pd.DataFrame(columns=["movieId","title","score"])
        sims = cosine_similarity(self.tfidf[i[0]], self.tfidf).ravel()
        idx = sims.argsort()[::-1][:k+1]
        out = self.movies.loc[idx, ["movieId","title"]].copy()
        out["score"] = sims[idx]
        return out[out["title"].str.lower() != title.lower()].head(k)

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"vectorizer": self.vectorizer, "tfidf": self.tfidf, "movies": self.movies}, path)

    @staticmethod
    def load(path: Path):
        bundle = joblib.load(path)
        cr = ContentRecommender()
        cr.vectorizer = bundle["vectorizer"]
        cr.tfidf = bundle["tfidf"]
        cr.movies = bundle["movies"]
        return cr

