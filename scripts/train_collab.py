from pathlib import Path
from src.data.loaders import load_ratings
from src.recs.collab_svd import CollabSVD

OUT = Path("data/models/svd_model.joblib")

if __name__ == "__main__":
    ratings = load_ratings()
    model = CollabSVD().fit(ratings)
    model.save(OUT)
    print(f"[OK] SVD model saved -> {OUT}")

