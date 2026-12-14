# Cell 1
import numpy as np
def batch_normalization(
    X: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    running_mean: np.ndarray = None,
    running_var: np.ndarray = None,
    momentum: float = 0.1,
    epsilon: float = 1e-5,
    training: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    if running_mean is None:
        running_mean = np.zeros((1, X.shape[1], 1, 1))
    if running_var is None:
        running_var = np.ones((1, X.shape[1], 1, 1))
    if training:
        mean = np.mean(X, axis=(0, 2, 3), keepdims=True)
        var = np.var(X, axis=(0, 2, 3), keepdims=True, ddof=0)
        running_mean = (1 - momentum) * running_mean + momentum * mean
        running_var = (1 - momentum) * running_var + momentum * var
    else:
        mean = running_mean
        var = running_var
    X_norm = (X - mean) / np.sqrt(var + epsilon)
    output = gamma * X_norm + beta
    return output, running_mean, running_var