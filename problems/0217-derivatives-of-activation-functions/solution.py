# Cell 1
# Cell 1
import math
def activation_derivatives(x: float) -> dict[str, float]:
    """
    Compute the derivatives of Sigmoid, Tanh, and ReLU at a given point x.
    Args:
        x: Input value
    Returns:
        Dictionary with keys 'sigmoid', 'tanh', 'relu' and their derivative values
    """
    derivative_sigmoid = (1/(1+math.exp(-x)))*(1 - (1/(1+math.exp(-x))))
    derivative_tanh = 1 - (math.tanh(x))**2
    if x > 0:
        derivative_relu = 1
    else: 
        derivative_relu = 0
    return {
        'sigmoid': derivative_sigmoid,
        'tanh': derivative_tanh,
        'relu': derivative_relu
    }