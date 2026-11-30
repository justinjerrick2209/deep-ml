# Cell 1
import numpy as np
def gradient_descent(X, y, weights, learning_rate, n_epochs, batch_size=1, method='batch'):
    """
    Perform gradient descent optimization.
    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size for gradient descent
        n_epochs: Number of complete passes through the dataset
        batch_size: Size of batches for mini-batch gradient descent (default: 1)
        method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')
    Returns:
        Optimized weights
    """
    weights = weights.copy()
    m = len(X)

    if method == "batch":
        for i in range(n_epochs):
            predicted = X @ weights
            error = predicted - y
            gradient = (2/m) * (X.T @ error)
            weights -= learning_rate * gradient
        return weights.tolist()

    elif method == "stochastic":
        for i in range(n_epochs):
            for j in range(m):
                predicted = X[j] @ weights
                error = predicted - y[j]
                gradient = 2 * error * X[j]
                weights -= learning_rate * gradient
        return weights.tolist()

    elif method == "mini_batch":
        for i in range(n_epochs):
            for start in range(0, m, batch_size):
                end = start + batch_size
                X_batch = X[start:end]
                y_batch = y[start:end]
                b = len(X_batch)
                predicted = X_batch @ weights
                error = predicted - y_batch
                gradient = (2/b) * (X_batch.T @ error)
                weights -= learning_rate * gradient
        return weights.tolist()