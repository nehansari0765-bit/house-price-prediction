# 🏡 House Price Prediction using Machine Learning

A complete end-to-end Machine Learning project that predicts California house prices using multiple regression algorithms. The project follows a modular software architecture with separate components for data loading, preprocessing, model evaluation, training, and inference.

---

## 📌 Project Overview

This project predicts the median house value of California districts using demographic and geographical information.

Instead of building the project inside a single Jupyter Notebook, the code has been organized into reusable Python modules to resemble a real-world Machine Learning project.

The project includes:

- Data preprocessing pipeline
- Stratified train-test split
- Feature engineering
- Model comparison
- Model training
- Model persistence
- Prediction on unseen data

---

## 🚀 Features

- Modular project structure
- Data preprocessing using Scikit-Learn Pipeline
- Automatic handling of missing values
- One-Hot Encoding for categorical features
- Feature Scaling
- Stratified Sampling
- Comparison of multiple ML models
- Automatic selection of Random Forest Regressor
- Saved model and preprocessing pipeline
- Prediction on new data
- Clean and reusable codebase

---

## 📂 Project Structure

```
house_price_prediction/
│
├── data/
│   ├── raw/
│   │   └── housing.csv
│   │
│   └── processed/
│       ├── input.csv
│       └── output.csv
│
├── images/
│
├── models/
│   ├── model.pkl
│   └── pipeline.pkl
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── evaluation.py
│   ├── model_builder.py
│   ├── inference.py
│   ├── utils.py
│   └── main.py
│
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Joblib

---

## 🤖 Machine Learning Models

The following regression models were evaluated:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

The best-performing model was selected based on Cross-Validation RMSE.

---

## 📊 Model Performance

| Model | Mean RMSE |
|---------|----------:|
| Random Forest | ~49,432 |
| Decision Tree | ~69,081 |
| Linear Regression | ~69,204 |

**Best Model:** Random Forest Regressor

---

## ⚙️ Installation

Clone the repository

```bash
git clone <repository-url>
```

Move into the project directory

```bash
cd house_price_prediction
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Project

```bash
python src/main.py
```

The program will:

- Load the dataset
- Split training and testing data
- Preprocess features
- Evaluate multiple models
- Train the Random Forest model
- Save the trained model
- Generate predictions
- Save predictions to:

```
data/processed/output.csv
```

---

## 📈 Future Improvements

- Hyperparameter tuning using GridSearchCV
- Model deployment using Flask or FastAPI
- Interactive web application
- Docker support
- CI/CD pipeline
- Cloud deployment

---

## 👩‍💻 Author

**Neha Ansari**

Machine Learning & Data Analytics Enthusiast

---