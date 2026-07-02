"""
model_builder.py

This module is responsible for:
1. Training the Random Forest model.
2. Saving the trained model.
3. Saving the preprocessing pipeline.
"""

import joblib

from sklearn.ensemble import RandomForestRegressor

from config import MODEL_PATH, PIPELINE_PATH


def train_model(training_features, training_labels):
    """
    Train the Random Forest Regression model.

    Parameters
    ----------
    training_features
        Preprocessed training features.

    training_labels
        Target values.

    Returns
    -------
    RandomForestRegressor
        Trained Random Forest model.
    """

    trained_model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    )

    trained_model.fit(
        training_features,
        training_labels,
    )

    return trained_model


def save_model(
    trained_model,
    preprocessing_pipeline,
):
    """
    Save the trained model and preprocessing pipeline.
    """

    joblib.dump(
        trained_model,
        MODEL_PATH,
    )

    joblib.dump(
        preprocessing_pipeline,
        PIPELINE_PATH,
    )

    print("\n" + "=" * 60)
    print("MODEL SAVED SUCCESSFULLY")
    print("=" * 60)
    print(f"Model Path    : {MODEL_PATH}")
    print(f"Pipeline Path : {PIPELINE_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    print(
        "This module is intended to be imported into main.py."
    )