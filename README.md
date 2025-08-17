# Anomaly Detection with Isolation Forest

This project demonstrates how to use an Isolation Forest model to detect anomalies in synthetic customer transaction data.

## Project Structure

- `main.py`: The main script to run the anomaly detection process.
- `src/anomaly_detection.py`: Contains the core logic for generating synthetic data and the anomaly detection model.
- `tests/test_anomaly_detection.py`: Contains unit tests for the project.
- `requirements.txt`: The list of Python dependencies.

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the main script:**
   ```bash
   python main.py
   ```
   This will generate synthetic data, train the model, detect anomalies, and print the results.

3. **Run the tests:**
   ```bash
   pytest
   ```

## How it Works

### 1. Synthetic Data Generation

The `generate_transactions` function in `src/anomaly_detection.py` creates a synthetic dataset of customer transactions. It includes normal transactions and a small percentage of anomalous transactions with unusually high amounts.

### 2. Anomaly Detection

The `AnomalyDetector` class in `src/anomaly_detection.py` uses the `IsolationForest` algorithm from `scikit-learn` to identify anomalies. The model is trained on the transaction data and then used to predict which transactions are outliers.
