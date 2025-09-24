from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

def load_ratings() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "raw" / "ratings.csv")

def load_movies() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "raw" / "movies.csv")

def save_interim(df: pd.DataFrame, name: str):
    out = DATA_DIR / "interim" / f"{name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

def load_interim(name: str) -> pd.DataFrame:
    return pd.read_parquet(DATA_DIR / "interim" / f"{name}.parquet")

