"""
evaluation.py

This module evaluates multiple machine learning regression models
using cross-validation.
"""

import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeRegressor


def evaluate_models(training_features, training_labels):
    """
    Evaluate multiple regression models using 10-fold cross-validation.

    Parameters
    ----------
    training_features :
        Preprocessed training features.

    training_labels :
        Target values.

    Returns
    -------
    pandas.DataFrame
        Model comparison table.
    """

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(
            random_state=42,
            n_estimators=100,
            n_jobs=-1,
        ),
    }

    results = []

    print("\n" + "=" * 65)
    print("MODEL EVALUATION")
    print("=" * 65)

    for model_name, model in models.items():

        rmse_scores = -cross_val_score(
            estimator=model,
            X=training_features,
            y=training_labels,
            scoring="neg_root_mean_squared_error",
            cv=10,
            n_jobs=-1,
        )

        results.append(
            {
                "Model": model_name,
                "Mean RMSE": round(rmse_scores.mean(), 2),
                "Standard Deviation": round(rmse_scores.std(), 2),
            }
        )

    results_dataframe = pd.DataFrame(results)

    results_dataframe = results_dataframe.sort_values(
        by="Mean RMSE"
    ).reset_index(drop=True)

    print(results_dataframe.to_string(index=False))

    print("=" * 65)
    print(
        f"Best Model : {results_dataframe.iloc[0]['Model']}"
    )
    print("=" * 65)

    return results_dataframe


if __name__ == "__main__":
    print(
        "This module is intended to be imported into main.py."
    )