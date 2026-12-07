# Rainfall Prediction Using Machine Learning (Classification)

## Project Overview

This project presents a machine learning-based rainfall prediction system using classification techniques. The system utilizes historical meteorological data from the `Rainfall_data.csv` dataset to predict whether rainfall is likely to occur based on different weather-related parameters.

A classification-based machine learning model is developed using Python and Scikit-learn and integrated into an interactive web application using Streamlit. The application allows users to enter meteorological parameters and obtain a rainfall prediction through a simple and user-friendly interface.

The primary objective of this project is to demonstrate the application of machine learning classification techniques for rainfall prediction and to provide an accessible web-based tool for weather analysis.

## Key Features

- Machine learning-based rainfall classification.
- Historical weather data analysis using `Rainfall_data.csv`.
- Data preprocessing and feature selection.
- Classification model training and evaluation.
- Interactive web interface developed using Streamlit.
- Prediction based on user-provided weather parameters.
- Pre-trained machine learning model integration using Joblib.
- Web-based deployment for public accessibility.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning and classification |
| Joblib | Model serialization and loading |
| Streamlit | Interactive web application |
| Matplotlib | Data visualization (if used) |
| Seaborn | Statistical visualization (if used) |
| Jupyter Notebook | Model development and experimentation |

## Dataset Description

The project uses the `Rainfall_data.csv` dataset, which contains historical weather observations and corresponding rainfall information.

The dataset is utilized for:

- Exploratory Data Analysis (EDA).
- Handling missing values and data preprocessing.
- Feature selection and preparation.
- Training and testing the classification model.
- Evaluating the performance of the developed model.

The target variable represents the rainfall class, which the classification model learns to predict from the meteorological input features.

## Project Structure

```text
Rainfall-Classification-ML/
│
├── rainfall_classification_app.py
├── rainfall_classification_model.joblib
├── requirements.txt
├── README.md
└── Rainfall_data.csv  (optional)
```

*Note: The dataset is not required during application execution if the trained model is already saved and the Streamlit application uses only the model for prediction.*

## Installation and Execution

Follow the steps below to run the application locally.

### 1. Clone the Repository

```bash
git clone https://github.com/kaushik801/Rainfall-Classification-ML.git
```

### 2. Navigate to the Project Directory

```bash
cd Rainfall-Classification-ML
```

### 3. Install Required Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run rainfall_classification_app.py
```

The application will automatically open in your default web browser.

## How to Use the Application

1. Open the Rainfall Classification web application.
2. Enter the required meteorological parameters.
3. Click the prediction button.
4. The application processes the input values using the trained classification model.
5. The predicted rainfall class is displayed on the screen.

## Model Deployment

The trained classification model is saved in Joblib format:

`rainfall_classification_model.joblib`

The Streamlit application loads this pre-trained model and performs rainfall classification based on the user's input parameters.

The application is deployed using **Streamlit Community Cloud**, making the rainfall prediction system accessible through a public web URL.

## Performance Evaluation

The classification model can be evaluated using the following performance metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

These metrics help assess the model's ability to correctly identify rainfall and non-rainfall conditions.

## Future Scope

The project can be extended through the following research and development activities:

- Comparison of multiple classification algorithms.
- Hyperparameter optimization for improved prediction performance.
- Integration of real-time meteorological data.
- Development of rainfall amount prediction using regression techniques.
- Integration of cloud image-based rainfall classification.
- Development of an integrated weather forecasting and early warning system.
- Extension towards flood and other weather-related hazard prediction.

## Author

**Kaushik Sinha**  
Assistant Professor  
Department of Computer Science and Engineering

## Acknowledgement

This project is part of ongoing research and development activities in machine learning-based weather analysis and rainfall prediction.

## License

This project is intended for academic, educational, and research purposes. Please contact the author before using or redistributing the project for commercial purposes.
