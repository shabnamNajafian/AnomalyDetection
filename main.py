from src.anomaly_detection import generate_transactions, AnomalyDetector
import pandas as pd

def main():
    """
    Main function to run the anomaly detection process.
    """
    # 1. Generate synthetic transaction data
    print("Generating synthetic transaction data...")
    transactions_df = generate_transactions(num_transactions=2000, num_customers=200, anomaly_rate=0.05)
    print(f"Generated {len(transactions_df)} transactions.")
    print(f"Number of actual anomalies: {transactions_df['is_anomaly'].sum()}")
    print("-" * 30)

    # 2. Prepare data for the model
    # For simplicity, we'll use transaction_amount and a numerical representation of the timestamp
    features = transactions_df[['transaction_amount']].copy()
    features['timestamp_unix'] = transactions_df['timestamp'].astype(int) // 10**9

    # 3. Create and train the anomaly detection model
    print("Training the anomaly detection model...")
    anomaly_detector = AnomalyDetector(contamination=0.05)
    anomaly_detector.fit(features)
    print("Model training complete.")
    print("-" * 30)

    # 4. Predict anomalies in the data
    print("Detecting anomalies...")
    predictions = anomaly_detector.predict(features)
    transactions_df['predicted_anomaly'] = predictions

    # The model returns -1 for anomalies and 1 for normal transactions.
    # We'll convert this to a boolean for easier interpretation.
    transactions_df['predicted_anomaly'] = transactions_df['predicted_anomaly'] == -1

    detected_anomalies = transactions_df[transactions_df['predicted_anomaly']]
    print(f"Detected {len(detected_anomalies)} anomalies.")
    print("-" * 30)

    # 5. Print the detected anomalies
    print("Detected Anomalies:")
    if len(detected_anomalies) > 0:
        print(detected_anomalies[['customer_id', 'transaction_amount', 'timestamp']])
    else:
        print("No anomalies detected.")

    print("-" * 30)

    # 6. Evaluate the model (optional, but good practice)
    actual_anomalies = transactions_df['is_anomaly']
    predicted_anomalies = transactions_df['predicted_anomaly']

    from sklearn.metrics import classification_report
    print("Classification Report:")
    print(classification_report(actual_anomalies, predicted_anomalies, target_names=['Normal', 'Anomaly']))


if __name__ == "__main__":
    main()
