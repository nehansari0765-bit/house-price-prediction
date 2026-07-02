"""
utils.py

This module contains helper functions used throughout the project.
"""

from pathlib import Path


def print_section(title: str):
    """
    Print a formatted section heading.
    """

    print("\n" + "=" * 60)
    print(title.upper())
    print("=" * 60)


def model_exists(model_path: Path) -> bool:
    """
    Check whether the trained model already exists.

    Parameters
    ----------
    model_path : Path
        Path to the saved model.

    Returns
    -------
    bool
        True if the model exists, otherwise False.
    """

    return model_path.exists()