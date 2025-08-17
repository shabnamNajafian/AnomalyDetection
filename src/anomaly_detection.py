import pandas as pd
import numpy as np

def generate_transactions(num_transactions=1000, num_customers=100, anomaly_rate=0.05):
    """
    Generates a synthetic customer transaction dataset.

    Args:
        num_transactions (int): The total number of transactions to generate.
        num_customers (int): The number of unique customers.
        anomaly_rate (float): The percentage of transactions that should be anomalies.

    Returns:
        pandas.DataFrame: A DataFrame containing the synthetic transaction data with columns:
                          'customer_id', 'transaction_amount', 'timestamp', and 'is_anomaly'.
    """
    # Generate customer IDs
    customer_ids = np.random.randint(1, num_customers + 1, num_transactions)

    # Generate transaction amounts
    transaction_amounts = np.random.normal(loc=50, scale=15, size=num_transactions)
    transaction_amounts = np.round(transaction_amounts, 2)

    # Make sure no transaction amount is negative
    transaction_amounts[transaction_amounts < 0] = 5

    # Generate timestamps
    start_date = pd.to_datetime('2023-01-01')
    end_date = pd.to_datetime('2023-12-31')
    time_diff = (end_date - start_date).total_seconds()
    random_seconds = np.random.uniform(0, time_diff, num_transactions)
    timestamps = start_date + pd.to_timedelta(random_seconds, unit='s')

    # Create initial dataframe
    transactions_df = pd.DataFrame({
        'customer_id': customer_ids,
        'transaction_amount': transaction_amounts,
        'timestamp': timestamps,
        'is_anomaly': False
    })

    # Introduce anomalies
    num_anomalies = int(num_transactions * anomaly_rate)
    anomaly_indices = np.random.choice(transactions_df.index, num_anomalies, replace=False)

    # Make anomalous transactions have unusually high amounts
    transactions_df.loc[anomaly_indices, 'transaction_amount'] = np.random.uniform(300, 1000, num_anomalies)
    transactions_df.loc[anomaly_indices, 'is_anomaly'] = True

    # Round transaction amounts again after adding anomalies
    transactions_df['transaction_amount'] = np.round(transactions_df['transaction_amount'], 2)

    return transactions_df

from sklearn.ensemble import IsolationForest

class AnomalyDetector:
    """
    A wrapper class for the Isolation Forest anomaly detection model.
    """
    def __init__(self, contamination=0.05, random_state=42):
        """
        Initializes the AnomalyDetector.

        Args:
            contamination (float): The proportion of outliers in the data set.
            random_state (int): The random seed for the Isolation Forest model.
        """
        self.model = IsolationForest(contamination=contamination, random_state=random_state)

    def fit(self, X):
        """
        Fits the Isolation Forest model to the training data.

        Args:
            X (pandas.DataFrame): The training input samples.
        """
        self.model.fit(X)

    def predict(self, X):
        """
        Predicts if a particular sample is an outlier or not.

        Args:
            X (pandas.DataFrame): The input samples to predict.

        Returns:
            numpy.ndarray: An array of predictions where -1 indicates an anomaly and 1 indicates a normal observation.
        """
        return self.model.predict(X)
