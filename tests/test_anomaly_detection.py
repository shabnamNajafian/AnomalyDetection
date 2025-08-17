import unittest
import pandas as pd
import numpy as np
from src.anomaly_detection import generate_transactions, AnomalyDetector

class TestAnomalyDetection(unittest.TestCase):

    def test_generate_transactions(self):
        """
        Tests the generate_transactions function.
        """
        num_transactions = 100
        anomaly_rate = 0.1
        transactions_df = generate_transactions(num_transactions=num_transactions, anomaly_rate=anomaly_rate)

        # Check if the DataFrame has the correct shape and columns
        self.assertEqual(transactions_df.shape[0], num_transactions)
        self.assertIn('customer_id', transactions_df.columns)
        self.assertIn('transaction_amount', transactions_df.columns)
        self.assertIn('timestamp', transactions_df.columns)
        self.assertIn('is_anomaly', transactions_df.columns)

        # Check the number of anomalies
        expected_anomalies = int(num_transactions * anomaly_rate)
        self.assertEqual(transactions_df['is_anomaly'].sum(), expected_anomalies)

    def test_anomaly_detector(self):
        """
        Tests the AnomalyDetector class.
        """
        # Create a simple dataset with a clear anomaly
        data = {
            'feature1': [10, 11, 10, 12, 11, 1000],
            'feature2': [5, 6, 5, 5, 6, 500]
        }
        X_train = pd.DataFrame(data)

        # The last data point is the anomaly
        is_anomaly = [False, False, False, False, False, True]

        # Initialize and fit the model
        detector = AnomalyDetector(contamination=0.17) # contamination should be roughly 1/6
        detector.fit(X_train)

        # Predict
        predictions = detector.predict(X_train)
        predicted_anomalies = predictions == -1

        # The model should identify the last point as an anomaly
        self.assertTrue(predicted_anomalies[-1])
        # The model should not identify the first point as an anomaly
        self.assertFalse(predicted_anomalies[0])

if __name__ == '__main__':
    unittest.main()
