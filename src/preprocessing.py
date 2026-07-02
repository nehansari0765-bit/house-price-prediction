"""
preprocessing.py

This module is responsible for:
1. Creating a stratified train-test split
2. Saving the test data for inference
3. Building the preprocessing pipeline
4. Preparing the training data
"""

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import INPUT_DATA_PATH


def split_dataset(housing_dataframe: pd.DataFrame):
    """
    Split the dataset using Stratified Shuffle Split.

    Parameters
    ----------
    housing_dataframe : pd.DataFrame
        Complete housing dataset.

    Returns
    -------
    pd.DataFrame
        Training dataset.
    """

    dataset = housing_dataframe.copy()

    dataset["income_category"] = pd.cut(
        dataset["median_income"],
        bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
        labels=[1, 2, 3, 4, 5],
    )

    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42,
    )

    for train_index, test_index in splitter.split(
        dataset,
        dataset["income_category"],
    ):

        training_dataframe = dataset.loc[train_index].drop(
            "income_category",
            axis=1,
        )

        testing_dataframe = dataset.loc[test_index].drop(
            "income_category",
            axis=1,
        )

    # Save only features for future prediction
    testing_dataframe.drop(
        "median_house_value",
        axis=1,
    ).to_csv(
        INPUT_DATA_PATH,
        index=False,
    )

    return training_dataframe


def build_preprocessing_pipeline():
    """
    Build the preprocessing pipeline.

    Returns
    -------
    ColumnTransformer
        Complete preprocessing pipeline.
    """

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )

    preprocessing_pipeline = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                [
                    "longitude",
                    "latitude",
                    "housing_median_age",
                    "total_rooms",
                    "total_bedrooms",
                    "population",
                    "households",
                    "median_income",
                ],
            ),
            (
                "categorical",
                categorical_pipeline,
                ["ocean_proximity"],
            ),
        ]
    )

    return preprocessing_pipeline


def prepare_training_data(training_dataframe: pd.DataFrame):
    """
    Prepare the training data for machine learning.

    Parameters
    ----------
    training_dataframe : pd.DataFrame

    Returns
    -------
    tuple
        (
            prepared_features,
            training_labels,
            preprocessing_pipeline
        )
    """

    training_labels = training_dataframe[
        "median_house_value"
    ].copy()

    training_features = training_dataframe.drop(
        "median_house_value",
        axis=1,
    )

    preprocessing_pipeline = build_preprocessing_pipeline()

    prepared_features = preprocessing_pipeline.fit_transform(
        training_features
    )

    return (
        prepared_features,
        training_labels,
        preprocessing_pipeline,
    )