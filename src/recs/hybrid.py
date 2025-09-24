import pandas as pd

def hybrid_rank(content_df: pd.DataFrame, collab_preds: list, alpha=0.5):
    collab_df = pd.DataFrame(collab_preds, columns=["movieId","score_cf"])
    df = content_df.merge(collab_df, on="movieId", how="left")
    if df["score_cf"].isna().all():
        df["score_cf"] = 0.0
    else:
        df["score_cf"] = df["score_cf"].fillna(df["score_cf"].median())
    df["hybrid"] = alpha*df["score"] + (1-alpha)*df["score_cf"]
    return df.sort_values("hybrid", ascending=False)

