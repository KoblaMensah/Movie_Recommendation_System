#  Movie Recommendation System (Hybrid)

A hybrid movie recommendation engine that combines:
- **Content-based filtering** (TF-IDF on movie genres/metadata)
- **Collaborative filtering** (SVD using Surprise on user–movie ratings)

Built with **Python**, **scikit-learn**, **Surprise**, **Pandas**, and **Streamlit**.


## Features
- Recommend movies using **content similarity** (TF-IDF + cosine similarity)
- Recommend movies using **collaborative filtering** (SVD)
- **Hybrid strategy** to combine both approaches
- Streamlit UI for interactive recommendations
- Reproducible scripts for training and building artifacts

## How it Works (High Level)
### 1) Content-Based Filtering
- Converts genres/metadata into TF-IDF vectors
- Finds similar movies using cosine similarity
- Produces recommendations similar to a selected movie

### 2) Collaborative Filtering (SVD)
- Learns user and movie latent factors from ratings
- Predicts how a user might rate unseen movies
- Recommends top predicted movies

### 3) Hybrid Recommendation
- Combines content-based + collaborative results (weighted or merged ranking)
- Helps when:
  - new users have limited ratings (cold-start)
  - users want a balance of familiarity + discovery

## Project Structure
```bash
Movie_Recommendation_System/
├── app/                  # Streamlit app (UI)
├── data/                 # Datasets (movies/ratings)
├── notebooks/            # Explorations and experiments
├── scripts/              # Training/build scripts
│   ├── build_content.py  # builds TF-IDF artifacts
│   └── train_collab.py   # trains SVD model
├── src/                  # core recommendation logic (if used)
├── requirements.txt
├── runtime.txt
└── README.md
