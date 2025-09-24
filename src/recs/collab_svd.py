import pandas as pd
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split
import joblib
from pathlib import Path

class CollabSVD:
    def __init__(self, n_factors=100, random_state=42):
        self.algo = SVD(n_factors=n_factors, random_state=random_state)
        self.fitted = False

    def fit(self, ratings: pd.DataFrame):
        reader = Reader(rating_scale=(float(ratings["rating"].min()), float(ratings["rating"].max())))
        data = Dataset.load_from_df(ratings[["userId","movieId","rating"]], reader)
        trainset, _ = train_test_split(data, test_size=0.2, random_state=42)
        self.algo.fit(trainset)
        self.fitted = True
        return self

    def recommend_for_user(self, user_id, candidate_movie_ids, k=10):
        preds = [(mid, self.algo.predict(user_id, mid).est) for mid in candidate_movie_ids]
        preds.sort(key=lambda x: x[1], reverse=True)
        return preds[:k]

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.algo, path)

    @staticmethod
    def load(path: Path):
        model = CollabSVD()
        model.algo = joblib.load(path)
        model.fitted = True
        return model

