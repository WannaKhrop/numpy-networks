"""
Module containing the KeyQueryValueBlock layer.

Use it only for sequential input data of shape (batch_size, feature_dim, sequence_length).

Author: Ivan Khrop
Date: 11.10.2025
"""
import numpy as np
from nn_project.base.layer import BaseLayer, LayerType
from pydantic import Field

class KeyQueryValueBlock(BaseLayer):
    """
    Class representing a block that computes keys, queries, and values for attention mechanisms.

    Since all of them are linear projections of the input, they can be computed in a single block.

    Use it only for sequential input data of shape (batch_size, feature_dim, sequence_length).
    """

    # layer type
    name: LayerType = Field(default="KeyQueryValueBlock", frozen=True)
    input_shape: tuple[int, int] = Field(
        ..., 
        description="Shape of the input to the layer as (feature_dim, sequence_length)"
    )

    # heads and internal dimension
    n_heads: int = Field(description="Number of attention heads", gt=0)
    head_size: int = Field(description="Size of each attention head", gt=0)

    # projection parameters of the layer
    W: np.ndarray = Field(default_factory=lambda: np.empty(0))
    b: np.ndarray = Field(default_factory=lambda: np.empty(0))
    use_bias: bool = Field(default=True, description="Whether to use bias in the projections")

    # initialization
    seed: int | None = Field(default=None, description="Seed to initialize parameters.")

    def model_post_init(self, __context):
        # ensure parent hook is called
        super().model_post_init(__context)

        # validations
        if not isinstance(self.input_shape, tuple) or len(self.input_shape) != 2:
            raise ValueError("Input shape must be a tuple of (feature_dim, sequence_length) for Attention layer.")
        if self.n_heads <= 0:
            raise ValueError("Number of heads must be greater than 0.")
        if self.head_size <= 0:
            raise ValueError("Head size must be greater than 0.")

        # initialization scale and seed of a randomizer
        scale = 1.0 / np.sqrt(self.input_shape[0])
        np.random.seed(seed=self.seed)

        # parameters of the layer, projection matrices
        self.W = np.random.normal(
            size=(self.n_heads, self.head_size, self.input_shape[0]),
            loc=0.0,
            scale=scale,
        )

        self.b = np.random.normal(
            size=(self.n_heads, self.head_size),
            loc=0.0,
            scale=scale,
        )

        # adjust bias if it is required
        if not self.use_bias:
            self.b = np.zeros((self.n_heads, self.head_size))


    @property
    def output_shape(self) -> tuple[int, int, int]:
        return (self.n_heads, self.head_size, self.input_shape[1])


    def forward_check(self, x, *args, **kwargs):
        # check that input is a 3-dimensional tensor
        if len(x.shape) != 3:
            raise ValueError(
                "Input must be a 3-dimensional tensor for KeyQueryValueBlock layer."
                "Shaped as (batch_size, feature_dim, sequence_length)." \
                f"Got {x.shape} instead."
            )

        # check that input shape matches the layer's input shape
        if x.shape[1:] != self.input_shape:
            raise ValueError(
                "Input shape does not match the layer's input shape."
                f"Expected {self.input_shape}, got {x.shape[1:]}."
            )


    def backward_check(self, sensitivity, *args, **kwargs):
        # check that sensitivity is a 4-dimensional tensor
        if len(sensitivity.shape) != 4:
            raise ValueError(
                "Sensitivity must be a 4-dimensional tensor for KeyQueryValueBlock layer."
                "Shaped as (batch_size, n_heads, head_size, sequence_length)."
                f"Got {sensitivity.shape} instead."
            )

        # check that sensitivity shape matches the layer's output shape
        if sensitivity.shape[1:] != self.output_shape:
            raise ValueError(
                "Sensitivity shape does not match the layer's output shape."
                f"Expected {self.output_shape}, got {sensitivity.shape[1:]}."
            )
        
        # check that number of heads and head size match
        if sensitivity.shape[1] != self.n_heads or sensitivity.shape[2] != self.head_size:
            raise ValueError(
                "Sensitivity shape does not match the number of heads and head size."
                f"Expected ({self.n_heads}, {self.head_size}), got ({sensitivity.shape[1]}, {sensitivity.shape[2]})."
            )


    def update_check(self, sensitivity, x, lr, *args, **kwargs):
        # check that learning rate is positive
        if len(sensitivity.shape) != 4 or len(x.shape) != 3:
            raise ValueError(
                "Sensitivity and input must be 4D and 3D tensors respectively."
                "Sensitivity shaped as (batch_size, n_heads, head_size, sequence_length),"
                "Input shaped as (batch_size, feature_dim, sequence_length)."
                f"Got {sensitivity.shape} and {x.shape} instead."
            )
        
        # check that batch sizes match
        if x.shape[0] != sensitivity.shape[0]:
            raise ValueError(
                "Batch size of input and sensitivity must match."
                f"Got {x.shape[0]} and {sensitivity.shape[0]} instead."
            )
        
        # check that sequence lengths match
        if x.shape[2] != sensitivity.shape[3]:
            raise ValueError(
                "Sequence length of input and sensitivity must match."
                f"Got {x.shape[2]} and {sensitivity.shape[3]} instead."
            )


    def forward(self, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """
        Forward pass for the key/query/value block.
        
        Parameters
        ----------
        x : np.ndarray
            Input data of shape (batch_size, feature_dim, sequence_length)
        
        Returns
        -------
        np.ndarray
            Output data of shape (batch_size, n_heads, head_size, sequence_length)
        """
        # perform checks
        self.forward_check(x, *args, **kwargs)
        
        # unpack input shape
        batch_size, feature_dim, sequence_length = x.shape

        # create views for all data instances and reshape for matrix multiplication
        x_view = x.view().reshape(batch_size, 1, feature_dim, sequence_length)
        W_view = self.W.reshape(1, self.n_heads, self.head_size, feature_dim)
        b_view = self.b.reshape(1, self.n_heads, self.head_size, 1)

        # compute projections 
        # shape: (batch_size, n_heads, head_size, sequence_length)
        output: np.ndarray = np.matmul(W_view, x_view) + b_view

        return output


    def backward(self, sensitivity, *args, **kwargs) -> np.ndarray:
        # perform checks
        self.backward_check(sensitivity, *args, **kwargs)
        
        # unpack sensitivity shape
        batch_size, n_heads, head_size, sequence_length = sensitivity.shape

        # create views for all data instances and reshape for matrix multiplication
        W_view = self.W.view().transpose(batch_size, n_heads, self.input_shape[0], head_size)

        # calculate sensitivity for the previous layer
        # shape (batch_size, n_heads, feature_dim, sequence_length)
        sensitivity = np.matmul(W_view, sensitivity)

        # sum over heads to get shape (batch_size, feature_dim, sequence_length)
        sensitivity = np.sum(sensitivity, axis=1)
        return sensitivity


    def update(self, sensitivity, x, lr, *args, **kwargs):
        if self.is_training:
           # perform checks
            self.forward_check(x, *args, **kwargs)
            self.backward_check(sensitivity, *args, **kwargs)
            self.update_check(sensitivity, x, lr, *args, **kwargs)

            # unpack shapes
            batch_size, n_heads, head_size, sequence_length = sensitivity.shape
            _, feature_dim, _ = x.shape

            # createa views for data instances
            x_view = x.view().reshape(batch_size, 1, feature_dim, sequence_length)
            sensitivity_view = sensitivity.view()

            # transpose for easier calculations of gradients
            x_view = x_view.transpose(3, 1, 0, 2) # (sequence_length, 1, batch_size, feature_dim)
            sensitivity_view = sensitivity_view.transpose(3, 1, 2, 0) # (sequence_length, n_heads, head_size, batch_size)

            # calculate gradients for each head and average over sequence length and batch size
            d_W = np.matmul(sensitivity_view, x_view)
            d_W = np.sum(d_W, axis=0) / (batch_size * sequence_length) # (n_heads, head_size, feature_dim)
            self.W -= lr * d_W

            # calculate bias gradients
            if self.use_bias:
                d_b = np.sum(sensitivity_view, axis=(0, 3)) / (batch_size * sequence_length) # (n_heads, head_size)
                self.b -= lr * d_b
