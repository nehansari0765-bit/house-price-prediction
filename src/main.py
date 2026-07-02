"""
main.py

Main entry point for the House Price Prediction project.
"""

from config import (
    MODEL_PATH,
    create_directories,
)

from data_loader import load_dataset
from preprocessing import (
    split_dataset,
    prepare_training_data,
)
from evaluation import evaluate_models
from model_builder import (
    train_model,
    save_model,
)
from inference import run_inference
from utils import (
    model_exists,
    print_section,
)


def main():
    """
    Execute the complete machine learning pipeline.
    """

    # Create required folders if they don't exist
    create_directories()

    # --------------------------------------------------
    # Train the model (only if it doesn't already exist)
    # --------------------------------------------------
    if not model_exists(MODEL_PATH):

        print_section("Loading Dataset")
        housing_dataframe = load_dataset()

        print_section("Splitting Dataset")
        training_dataframe = split_dataset(housing_dataframe)

        print_section("Preparing Training Data")
        (
            training_features,
            training_labels,
            preprocessing_pipeline,
        ) = prepare_training_data(training_dataframe)

        print_section("Evaluating Models")
        evaluate_models(
            training_features,
            training_labels,
        )

        print_section("Training Random Forest Model")
        trained_model = train_model(
            training_features,
            training_labels,
        )

        print_section("Saving Model")
        save_model(
            trained_model,
            preprocessing_pipeline,
        )

    else:
        print_section("Model Already Exists")
        print("Using the saved model for prediction.")

    # --------------------------------------------------
    # Run Inference
    # --------------------------------------------------
    print_section("Running Inference")
    run_inference()

    print_section("Project Completed")


if __name__ == "__main__":
    main()