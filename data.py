from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"

COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
           "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]

NUMBERS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
YES_NO = ["sex", "fbs", "exang"]
CATEGORIES = ["cp", "restecg"]

# slope, ca and thal are left out: ca and thal need imaging,
# and all three have big gaps outside Cleveland.
FEATURES = NUMBERS + YES_NO + CATEGORIES


def load(hospital):
    df = pd.read_csv(DATA / f"processed.{hospital}.data", names=COLUMNS, na_values="?")
    df = df.drop_duplicates().reset_index(drop=True)

    # A blood pressure or cholesterol of 0 means it wasn't recorded
    df[["trestbps", "chol"]] = df[["trestbps", "chol"]].replace(0, np.nan)

    # num runs from 0 (no disease) to 4
    y = (df["num"] > 0).astype(int)
    X = df.drop(columns="num").astype(float)
    return X, y
