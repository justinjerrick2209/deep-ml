# Cell 1
import numpy as np
def sgd_update(X: np.ndarray, y: np.ndarray, weights: np.ndarray, learning_rate: float, n_iter: int) -> list:
    """
    Perform n_iter steps of stochastic gradient descent on a linear regression
    model with MSE loss, cycling through samples in order.
    Returns the final weight vector as a Python list.
    """
    weights = weights.copy()
    for i in range(n_iter):
        idx = i % len(X)
        y_predicted = X[idx] @ weights
        error = y_predicted - y[idx]
        gradient = 2 * error * X[idx]
        weights = weights - learning_rate * gradient
    return weights.tolist()