# Fraud Detection Using Autoencoders

## Project Overview

Fraud Detection Using Autoencoders is a Machine Learning project that identifies potentially fraudulent credit card transactions using an unsupervised deep learning approach.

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
Fraud-Detection-Using-Autoencoders/
│
├── artifacts/
│   ├── autoencoder.keras
│   ├── scaler.pkl
│   └── threshold.pkl
│
├── dataset/
│   └── creditcard.csv
│
├── app.py
├── eda.py
├── train.py
├── requirements.txt
├── .gitignore
├── README.md
│
├── dashboard.png
├── dataset.png
├── fraud_results.png
├── pie_chart.png
├── error_graph.png
└── confusion_matrix.png
```

## Dataset

The project uses the Credit Card Fraud Detection dataset from Kaggle.

**Dataset Source:**  
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The dataset contains transaction information, including 28 anonymized features, transaction amount, time, and a class label.

Download `creditcard.csv` and place it inside the `dataset` folder.

## How It Works

1. Load the credit card transaction dataset.
2. Perform Exploratory Data Analysis.
3. Separate normal transactions from fraudulent transactions.
4. Scale the input features using StandardScaler.
5. Train an Autoencoder using normal transactions.
6. Calculate reconstruction errors.
7. Determine an anomaly detection threshold.
8. Identify transactions whose reconstruction errors exceed the threshold.
9. Display prediction results through a Streamlit dashboard.

## Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/gurramsuryarushimita4052-star/Fraud-Detection-Using-Autoencoders.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Fraud-Detection-Using-Autoencoders
```

### Step 3: Install Required Libraries

```bash
pip install -r requirements.txt
```

## Model Training

Run the training script:

```bash
python train.py
```

The Autoencoder learns patterns from normal credit card transactions and calculates a reconstruction error threshold.

The training process generates the following files inside the `artifacts` folder:

- `autoencoder.keras`
- `scaler.pkl`
- `threshold.pkl`

### Important Note

The dataset and trained model artifacts are not included in this GitHub repository.

To run the project:

1. Download the Credit Card Fraud Detection dataset from Kaggle.
2. Create a `dataset` folder in the project directory.
3. Place `creditcard.csv` inside the `dataset` folder.
4. Install the required libraries using `pip install -r requirements.txt`.
5. Run `python train.py` to train the model and generate the artifacts.

## Run Exploratory Data Analysis

Execute the following command:

```bash
python eda.py
```

This script performs dataset analysis and generates visualizations to understand transaction patterns and class distribution.

## Run the Streamlit Application

Start the application using:

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal to access the interactive dashboard.

## Screenshots

### 1. Streamlit Dashboard

![Dashboard](dashboard.png)

### 2. Dataset Preview

![Dataset](dataset.png)

### 3. Fraud Detection Results

![Fraud Results](fraud_results.png)

### 4. Prediction Distribution

![Pie Chart](pie_chart.png)

### 5. Reconstruction Error Graph

![Error Graph](error_graph.png)

### 6. Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

## Important Note

This project uses an unsupervised anomaly detection approach.

Transactions flagged by the model are potential anomalies and are not automatically confirmed fraud cases.

Evaluation metrics depend on the dataset and the evaluation procedure.

## Future Enhancements

- Improve anomaly detection performance.
- Experiment with different Autoencoder architectures.
- Add real-time transaction monitoring.
- Deploy the application online.
- Improve dashboard design and reporting.

## Author

**GURRAM SURYA RUSHIMITA**

Machine Learning and Artificial Intelligence Project.

GitHub: https://github.com/gurramsuryarushimita4052-star

LinkedIn: https://www.linkedin.com/in/gurram-s-b4a0032b6
