"""
data_loader.py

This module is responsible for loading the California Housing dataset.
"""

import pandas as pd

from config import RAW_DATA_PATH


def load_dataset() -> pd.DataFrame:
    """
    Load the dataset from the raw data directory.

    Returns
    -------
    pd.DataFrame
        Loaded housing dataset.
    """

    try:
        housing_dataframe = pd.read_csv(RAW_DATA_PATH)

    except FileNotFoundError:
        raise FileNotFoundError(
            f"Dataset not found:\n{RAW_DATA_PATH}"
        )

    return housing_dataframe


if __name__ == "__main__":
    dataframe = load_dataset()

    print("=" * 50)
    print("Dataset Loaded Successfully")
    print("=" * 50)
    print(dataframe.head())
    print(f"\nRows    : {dataframe.shape[0]}")
    print(f"Columns : {dataframe.shape[1]}")