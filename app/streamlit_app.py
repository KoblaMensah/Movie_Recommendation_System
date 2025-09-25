import sys, os
from pathlib import Path
import subprocess 

CONTENT_PATH = "data/models/content_tfidf.joblib"

def ensure_content_model():
    if not Path(CONTENT_PATH).is_file():
        os.makedirs("data/models", exist_ok=True)
        # build the model from movies.csv
        subprocess.check_call(["python", "scripts/build_content.py"])


ensure_content_model()


# Ensure project root (one level up from /app) is on sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


import streamlit as st
from pathlib import Path
from src.recs.content_based import ContentRecommender
from src.recs.collab_svd import CollabSVD
from src.data.loaders import load_movies
from src.recs.hybrid import hybrid_rank

# Try to load collaborative filtering (Surprise SVD)
try:
    from src.recs.collab_svd import CollabSVD
    COLLAB_AVAILABLE = True
except Exception:
    COLLAB_AVAILABLE = False

CONTENT_PATH = Path("data/models/content_tfidf.joblib")
SVD_PATH = Path("data/models/svd_model.joblib")

st.title("🎬 Movie Recommender (Hybrid)")
movies = load_movies()

content = ContentRecommender.load(CONTENT_PATH)

if COLLAB_AVAILABLE and SVD_PATH.exists():
    svd = CollabSVD.load(SVD_PATH)
else:
    svd = None
    if not COLLAB_AVAILABLE:
        st.info("Collaborative filtering not available in this deployment. Using content-based only.")

title = st.selectbox("Pick a movie you like:", movies["title"].sort_values().unique())
alpha = st.slider("Blend (content vs. collaborative)", 0.0, 1.0, 0.6, 0.05)
user_id = st.text_input("Optional: Your userId (for collaborative boost)", value="")

if st.button("Recommend"):
    cb = content.similar_to_title(title, k=50)
    if svd and user_id.strip().isdigit():
        preds = svd.recommend_for_user(int(user_id), cb["movieId"].tolist(), k=50)
        ranked = hybrid_rank(cb, preds, alpha=alpha).head(10)
    else:
        ranked = cb.head(10).rename(columns={"score":"hybrid"})
    st.subheader("Top Recommendations")
    for _, row in ranked.iterrows():
        st.write(f"• {row['title']} (score: {row['hybrid']:.3f})")

