# Fraud Detection Using Autoencoders

## Project Overview

Fraud Detection Using Autoencoders is a machine learning project that identifies potentially fraudulent credit card transactions using an unsupervised deep learning approach.

The project uses an Autoencoder neural network to learn patterns from normal transactions. Transactions with high reconstruction errors are flagged as potential anomalies.

## Features

- Credit card transaction dataset analysis.
- Exploratory Data Analysis (EDA).
- Autoencoder-based anomaly detection.
- Data preprocessing and feature scaling.
- Automatic anomaly threshold calculation.
- Fraud prediction for uploaded CSV files.
- Interactive Streamlit dashboard.
- Visualizations and model evaluation metrics.
- Downloadable prediction results.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow / Keras
- Streamlit
- Joblib

## Project Structure

```text
FRAUD DETECTION USING AUTOENCODERS/
│
├── artifacts/
│   ├── autoencoder.keras
│   ├── scaler.pkl
│   └── threshold.pkl
│
├── dataset/
│   └── creditcard.csv
│
├── screenshots/
│   ├── dashboard.png
│   ├── dataset.png
│   ├── fraud_results.png
│   ├── pie_chart.png
│   ├── error_graph.png
│   └── confusion_matrix.png
│
├── app.py
├── eda.py
├── train.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset

The project uses the Credit Card Fraud Detection dataset from Kaggle.

**Dataset Source:**  
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The dataset contains transaction information, including 28 anonymized features, transaction amount, time, and a class label.

Download `creditcard.csv` and place it inside the `dataset` folder.

## How It Works

1. Load the credit card transaction dataset.
2. Perform exploratory data analysis.
3. Separate normal transactions from fraudulent transactions.
4. Scale the input features.
5. Train an Autoencoder using normal transactions.
6. Calculate reconstruction errors.
7. Determine an anomaly detection threshold.
8. Identify transactions whose reconstruction errors exceed the threshold.
9. Display results through a Streamlit dashboard.

## Installation

Clone the repository:

```bash
git clone https://github.com/gurramsuryarushimita4052-star/Fraud-Detection-Using-Autoencoders.git
```

Navigate to the project directory:

```bash
cd Fraud-Detection-Using-Autoencoders
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Model Training

Run the training script:

```bash
python train.py
```

The trained model, scaler, and threshold are saved inside the `artifacts` folder.

## Run Exploratory Data Analysis

```bash
python eda.py
```

## Run the Streamlit Application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal to access the dashboard.

## Screenshots

### 1. Streamlit Dashboard

![Dashboard](screenshots/dashboard.png)

### 2. Dataset Preview

![Dataset](screenshots/dataset.png)

### 3. Fraud Detection Results

![Fraud Results](screenshots/fraud_results.png)

### 4. Prediction Distribution

![Pie Chart](screenshots/pie_chart.png)

### 5. Reconstruction Error Graph

![Error Graph](screenshots/error_graph.png)

### 6. Confusion Matrix

![Confusion Matrix](screenshots/confusion_matrix.png)

## Important Note

This project uses an unsupervised anomaly detection approach. Transactions flagged by the model are potential anomalies, not automatically confirmed fraud cases.

Evaluation metrics depend on the dataset and the evaluation procedure.

## Future Enhancements

- Improve anomaly detection performance.
- Experiment with different Autoencoder architectures.
- Add real-time transaction monitoring.
- Deploy the application online.
- Improve dashboard design and reporting.

## Author

**GURRAM SURYA RUSHIMITA**

Machine Learning Project | Python | Deep Learning
