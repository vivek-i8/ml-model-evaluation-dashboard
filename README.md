# ML Model Evaluation Dashboard

## Overview
This project is a Streamlit dashboard that compares two machine learning classification models for credit card fraud detection.

## Problem Statement
Credit card fraud detection is a binary classification problem. The goal of this project is to compare two simple models and see which one performs better on the fraud dataset.

## Dataset
The project uses the local file:

`data/creditcard.csv`

If the dataset is very large, the app automatically uses a random sample of about 110,000 rows for faster execution.

## Technologies Used
- Python
- Streamlit
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## Dashboard Features
- Project title and short description
- Four metric cards for dataset overview
- Model performance table
- Performance summary card
- Confusion matrices for both models
- ROC curve comparison
- Grouped bar chart for metric comparison
- Final conclusion card

## Models Used
- Logistic Regression
- Decision Tree Classifier

## Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1 Score

## Project Structure
```text
ml-model-evaluation-dashboard/
├── app.py
├── data/
│   └── creditcard.csv
├── requirements.txt
└── README.md
```

## Installation
Install the required packages with:

```bash
pip install -r requirements.txt
```

## How to Run
Run the Streamlit dashboard with:

```bash
streamlit run app.py
```

## Learning Outcomes
- Loading and checking a dataset in Python
- Training simple classification models
- Comparing models using evaluation metrics
- Building a clean Streamlit dashboard
- Presenting results with tables and charts
