"""
inference.py

Loads the trained model and preprocessing pipeline,
predicts house prices for the test dataset,
and saves the predictions to output.csv.
"""

import joblib
import pandas as pd

from config import (
    INPUT_DATA_PATH,
    OUTPUT_DATA_PATH,
    MODEL_PATH,
    PIPELINE_PATH,
)


def run_inference():
    """
    Run inference on the saved test dataset.
    """

    print("\n" + "=" * 60)
    print("RUNNING INFERENCE")
    print("=" * 60)

    # Load trained model
    model = joblib.load(MODEL_PATH)

    # Load preprocessing pipeline
    pipeline = joblib.load(PIPELINE_PATH)

    # Load input data
    input_df = pd.read_csv(INPUT_DATA_PATH)

    print(f"Input rows : {len(input_df)}")

    if input_df.empty:
        raise ValueError("input.csv is empty.")

    # Transform data
    transformed_input = pipeline.transform(input_df)

    # Predict
    predictions = model.predict(transformed_input)

    print(f"Predictions generated : {len(predictions)}")

    # Create output dataframe
    output_df = input_df.copy()
    output_df["predicted_house_value"] = predictions

    # Save predictions
    output_df.to_csv(
        OUTPUT_DATA_PATH,
        index=False,
    )

    print("\nFirst five predictions:\n")
    print(output_df.head())

    print("\nOutput shape :", output_df.shape)

    print("\nResults saved successfully.")
    print(f"Location : {OUTPUT_DATA_PATH}")

    print("=" * 60)


if __name__ == "__main__":
    run_inference()