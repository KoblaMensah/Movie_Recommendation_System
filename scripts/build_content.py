from pathlib import Path
from src.data.loaders import load_movies
from src.recs.content_based import ContentRecommender

OUT = Path("data/models/content_tfidf.joblib")

if __name__ == "__main__":
    movies = load_movies()
    cr = ContentRecommender().fit(movies, text_col="genres")
    cr.save(OUT)
    print(f"[OK] content model saved -> {OUT}")

