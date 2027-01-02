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

# Step 5 - initialize_weights
def initialize_weights(in_dim, out_dim, scheme='he'):
    """Return (W, b) for a dense layer.

    Inputs:
      in_dim: int fan-in
      out_dim: int fan-out
      scheme: str initialization family (default 'he')

    Returns:
      W: np.ndarray shape (in_dim, out_dim), finite, symmetry-breaking,
         scale stable with depth (fan-in dependent)
      b: np.ndarray shape (out_dim,), near zero
    """
    sigma = np.sqrt(2 / (in_dim))

    W = np.random.randn(in_dim, out_dim) * sigma
    b = np.zeros((out_dim, ))

    return W, b

# Step 6 - make_loss
def make_loss(kind='cross_entropy'):
    """Return a classification loss_fn(logits, labels) -> (loss, d_logits).

    Inputs to loss_fn:
      logits: (batch, C) float array of raw class scores
      labels: (batch,) int array of class indices in [0, C)
    Outputs:
      loss: Python float, mean scalar loss over the batch (finite)
      d_logits: (batch, C) gradient of loss w.r.t. logits (finite)
    Must pass gradient_check, be minimized by confident correct predictions,
    and stay finite under saturated logits.
    """
    # TODO: your approach here
    def loss_fn(logits, labels):
      labels_one_hot = np.zeros_like(logits)
      labels_one_hot[np.arange(len(labels)), labels] = 1.0
      logits_shifted = logits - np.max(logits, axis=1, keepdims=True)
      y_hat =  np.exp(logits_shifted) / np.maximum(np.sum(np.exp(logits_shifted), axis=1, keepdims=True), 1e-12)

      loss = -1.0 * np.mean(np.sum(labels_one_hot * np.log(np.maximum(y_hat, 1e-12)), axis=1))
      d_logits = (y_hat - labels_one_hot) / len(logits)

      return loss, d_logits
    return loss_fn

# Step 7 - make_sequential
def make_sequential(layers):
    """Compose protocol-honoring layers into one sequential model.

    Inputs:
      layers: list of layer dicts, each with
        forward(x) -> (y, cache),
        backward(dout, cache) -> (dx, grads_dict),
        params: dict of ndarrays (possibly empty).

    Returns a dict with:
      forward(x) -> (y, caches)
        y: final activation after applying every layer in order
        caches: opaque structure needed by backward
      backward(dout, caches) -> (dx, grads_list)
        dx: gradient w.r.t. the original input x
        grads_list: list of length len(layers); grads_list[i] is the
          grads_dict from layers[i] ({} for param-free layers)
      params: aggregated live view of all layer params, length len(layers),
        same order as layers (so in-place updates affect the model)
    """

    params = []
    for layer in layers:
      params.append(layer.get("params"))

    def forward(x):

      x_temp = x.copy()
      caches = []
      
      y = x_temp # In case empty list
      for layer in layers:
        y, cache = layer.get("forward")(x_temp) 
        x_temp = y 
        caches.append(cache)

      return y, tuple(caches)

    def backward(dout, cache):

      n_layers = len(layers)
      grads_list = [None for _ in range(n_layers)]

      dx = dout # In case empty list

      for i in range(n_layers):
        dx, grads = layers[n_layers - (i + 1)].get("backward")(dout, cache[n_layers - (i + 1)])
        dout = dx 
        grads_list[n_layers - (i+1)] = grads

      return dx, grads_list

    return {
      "params" : params,
      "forward" : forward,
      "backward" : backward
    }

# Step 8 - forward_backward
def forward_backward(model, loss_fn, x, y):
    """Run one full forward-backward sweep on a batch.

    Inputs:
      model: sequential dict with 'forward', 'backward', 'params'
             model['forward'](x) -> (logits, caches)
             model['backward'](d_logits, caches) -> (dx, param_grads)
      loss_fn: callable (logits, y) -> (loss, d_logits)
      x: np.ndarray (batch, in_dim)
      y: np.ndarray (batch,) integer labels

    Returns:
      loss: float, scalar batch loss
      param_grads: nested np.ndarrays matching model['params'] layout
                   (gradients of loss w.r.t. every parameter)
    """

    logits, caches = model["forward"](x)

    # Compute Loss
    loss, d_logits = loss_fn(logits, y)

    dx, param_grads = model["backward"](d_logits, caches)

    return loss, param_grads

# Step 9 - make_optimizer
def make_optimizer(params, lr=1e-2, kind='sgd'):
    """Build an optimizer that updates params in place.

    Inputs:
      params: arrays, possibly nested in lists/dicts (or dict of arrays) to optimize
      lr: float learning rate
      kind: str algorithm name (e.g. 'sgd')

    Returns:
      dict with key 'step'. step(grads) applies one in-place update
      using grads structured like params. Parameter shapes must stay
      unchanged. Repeated steps must reduce a simple convex objective
      within a modest fixed budget and keep values finite.
    """
    def step(grads):

      for i in range(len(params)):

        if kind == "sgd":
          if type(params[i]) == dict:
            for key in params[i].keys():
              params[i][key] -= (lr * grads[i][key])
          else:
            params[i] -= (lr * grads[i])

    return {
      "step" : step
    }

# Step 10 - train_step
def train_step(model, loss_fn, optimizer, x_batch, y_batch):
    """Perform one complete optimization step over a minibatch.

    Inputs:
      model: sequential model dict with 'forward', 'backward', and 'params'
      loss_fn: callable (logits, y) -> (loss, d_logits)
      optimizer: dict with 'step'(grads) applying in-place parameter updates
      x_batch: np.ndarray of shape (B, D)
      y_batch: np.ndarray of shape (B,) integer class labels

    Returns:
      loss: float, scalar batch loss evaluated BEFORE the parameter update.
      Model parameters are updated in place; shapes unchanged and values finite.
    """

    # 1. Forward Pass and loss before the update
    loss_before, param_grads = forward_backward(model, loss_fn, x_batch, y_batch)
    params = model["params"]

    # 2. Update the parameters
    step_fn = optimizer.get("step")
    step_fn(param_grads)

    return loss_before

# Step 11 - train
def train(model, loss_fn, optimizer, x, y, epochs, batch_size, seed=0):
    """Run a deterministic minibatch training loop.

    Inputs:
      model: sequential model dict with 'forward', 'backward', 'params'
      loss_fn: callable (logits, y) -> (loss, d_logits)
      optimizer: dict with 'step'(grads) applying in-place parameter updates
      x: np.ndarray of shape (N, D) training features
      y: np.ndarray of shape (N,) integer class labels
      epochs: int, number of full passes over the data
      batch_size: int, minibatch size
      seed: int, RNG seed for deterministic shuffling / batching

    Returns:
      history: list[float] of length `epochs`; history[t] is the mean
      train_step loss over minibatches in epoch t.
      Model parameters are updated in place; shapes unchanged.
    """

    rng = np.random.default_rng(seed=seed)
    history = []

    for epoch in range(epochs):
      idx_shuffle = np.arange(len(x))
      rng.shuffle(idx_shuffle)

      epoch_losses = []
      for start in range(0, len(x), batch_size):
        indexes = idx_shuffle[start:start + batch_size]
        x_batch, y_batch = x[indexes], y[indexes]

        loss = train_step(model, loss_fn, optimizer, x_batch, y_batch)
        epoch_losses.append(loss)

      history.append(float(np.mean(epoch_losses)))

    return history

# Step 12 - design_network (not yet solved)
# TODO: implement

# Step 13 - improve_generalization (not yet solved)
# TODO: implement

