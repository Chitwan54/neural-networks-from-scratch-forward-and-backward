"""
Neural Networks From Scratch: Forward and Backward

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - numerical_gradient
def numerical_gradient(f, x, eps=1e-5):
    # TODO: Estimate the gradient of scalar f w.r.t. array x via central finite differences
    grad = np.zeros_like(x, dtype=float)
    indexes = np.ndindex(x.shape)

    for i in indexes:

        # Set original value to x + eps
        x[i] = x[i] + eps
        f_plus = f(x)

        # Set back to original values
        x[i] = x[i] - eps

        # Set to x - eps
        x[i] = x[i] - eps
        f_minus = f(x)

        # Set back to originla value
        x[i] = x[i] + eps

        df = (f_plus - f_minus) / (2.0 * eps)

        grad[i] = df
    
    return grad

# Step 2 - gradient_check
def gradient_check(analytic_grad, numeric_grad, tol=1e-5):
    # TODO: Return max relative error between analytic and numeric gradients.
    analytic_grad = np.asarray(analytic_grad)
    numeric_grad = np.asarray(numeric_grad)

    num = np.abs(analytic_grad - numeric_grad)
    denom = np.maximum(analytic_grad, numeric_grad)
    denom = np.maximum(denom, tol)

    return float(np.max(num / denom))

# Step 3 - make_dense
def make_dense(in_dim, out_dim, weight_init_fn):
    """Create a fully connected layer.

    Inputs:
      in_dim: int, input feature size
      out_dim: int, output feature size
      weight_init_fn: callable(in_dim, out_dim) -> (W, b)

    Returns layer dict with keys:
      params: {'W': (in_dim, out_dim), 'b': (out_dim,)}
      forward(x) -> (y, cache) with y shape (batch, out_dim)
      backward(dout, cache) -> (dx, grads) with grads {'W', 'b'}
        Analytic dx/dW/db must match numerical_gradient via gradient_check.
    """
    

    # 1. Weight Initialisation
    W, b = weight_init_fn(in_dim, out_dim)

    # 2. Forward Pass
    def forward(x):
      y = x @ W + b
      cache = (x, W, b)
      return y, cache

    # Backward pass
    def backward(dout, cache):
      x, W, b = cache

      # Chain Rule
      dx = dout @ W.T

      # dL/dW = dL/dy * dy/dW
      dW = x.T @ dout

      # dL/db = dL/dy * dy/dB
      db = np.sum(dout, axis=0)   

      return dx, {"W": dW, "b": db}

    params = {"W" : W, "b" : b}
    return {
      "params" : params,
      "forward" : forward,
      "backward" : backward
    }

# Step 4 - make_activation
def make_activation(kind='relu'):
    """Create a genuinely nonlinear elementwise activation layer.

    Args:
        kind: str nonlinearity name. Default 'relu' must implement ReLU
              (zero negatives, pass non-negatives). Other kinds optional.

    Returns:
        Layer dict with:
          forward(x) -> (y, cache)
            x, y: np.ndarray shape (batch, dim)
          backward(dout, cache) -> (dx, {})
            dout, dx: np.ndarray shape (batch, dim)
            param grad dict is always empty (no learnable params)

    Must be elementwise and non-affine; analytic dx must match
    numerical_gradient / gradient_check.
    """
    # TODO: your approach here
    params = dict()

    def forward(x):

      if kind == "relu":
        y = np.maximum(0, x)
      elif kind == "tanh":
        y = np.tanh(x)
      elif kind == "sigmoid":
        y = 1 / (1 + np.exp(-x))
      
      return y, (x, y)

    def backward(dout, cache):
      x, y = cache

      if kind == "relu":
        dx = dout * (x > 0)
      elif kind == "tanh":
        dx = dout * (1 - (y ** 2))
      elif kind == "sigmoid":
        dx = dout * (y * (1-y))

      params_grad = {}

      return dx, params_grad

    return {
      "params" : params,
      "forward" : forward,
      "backward" : backward
    }

# Step 5 - initialize_weights (not yet solved)
# TODO: implement

# Step 6 - make_loss (not yet solved)
# TODO: implement

# Step 7 - make_sequential (not yet solved)
# TODO: implement

# Step 8 - forward_backward (not yet solved)
# TODO: implement

# Step 9 - make_optimizer (not yet solved)
# TODO: implement

# Step 10 - train_step (not yet solved)
# TODO: implement

# Step 11 - train (not yet solved)
# TODO: implement

# Step 12 - design_network (not yet solved)
# TODO: implement

# Step 13 - improve_generalization (not yet solved)
# TODO: implement

