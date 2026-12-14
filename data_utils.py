"""Loading and cleaning the symptom dataset."""
import pandas as pd

from config import TARGET_COLUMN, TRAIN_PATH


def load_dataset(path=TRAIN_PATH):
    """Read the CSV and tidy up column names and stray columns."""
    df = pd.read_csv(path)

    # Some copies of this dataset have an empty trailing column; drop it.
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

    # Column names can contain stray spaces (e.g. "spotting_ urination").
    df.columns = df.columns.str.strip().str.replace(" ", "", regex=False)
    df = df.dropna(axis=1, how="all")
    return df


def split_features_labels(df):
    """Return (X, y) where X holds the symptom columns and y the disease."""
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    return X, y


def get_symptom_list(df):
    """All symptom names the model understands."""
    return list(split_features_labels(df)[0].columns)
