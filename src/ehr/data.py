import pandas as pd


def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def ensure_target(df: pd.DataFrame) -> pd.DataFrame:
    for col in ["target", "cardio", "TenYearCHD", "num"]:
        if col in df.columns:
            if col == "num":
                df["target"] = (df[col] > 0).astype(int)
            else:
                df["target"] = df[col].astype(int)
            return df
    raise ValueError("Expected label in ['target','cardio','TenYearCHD','num'].")


def split(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    from sklearn.model_selection import train_test_split
    X = df.drop(columns=["target"])
    y = df["target"]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)