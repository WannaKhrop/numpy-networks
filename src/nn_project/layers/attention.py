import numpy as np
from nn_project.activations.softmax import Softmax 
from pydantic import Field, BaseModel

class AttentionBlock(BaseModel):
    """Class representing an attention layer in a neural network."""

    # basic parameters of the layer
    mask_future: bool = Field(
        default=False, 
        description="Whether to mask future tokens in the attention mechanism"
    )

    # softmax function to calculate attention weights
    softmax: Softmax = Field(default_factory=lambda: Softmax(temperature=1.0))

    def forward_check(
        self,
        keys: np.ndarray,
        queries: np.ndarray,
        values: np.ndarray,
        *args, 
        **kwargs
    ):
        # check that dimensions match
        if len(keys.shape) != 4 or len(queries.shape) != 4 or len(values.shape) != 4:
            raise ValueError(
                "Keys, queries, and values must be 4D tensors of shape (batch_size, n_heads, head_dim, sequence_length)."
                f"Got {keys.shape}, {queries.shape}, and {values.shape} instead."
            )
        
        # check that dimensoins of keys and values match
        if keys.shape != values.shape:
            raise ValueError(
                "All shapes of keys and values must match."
                f"Got Keys of size {keys.shape} and Values of size {values.shape} instead."
            )
    
        # check that batch sizes match
        if keys.shape[0] != queries.shape[0] or keys.shape[0] != values.shape[0]:
            raise ValueError(
                "Batch sizes of keys, queries, and values must match."
                f"Got {keys.shape[0]}, {queries.shape[0]}, and {values.shape[0]} instead."
            )
        
        # check that number of heads and head sizes match
        if keys.shape[1] != queries.shape[1] or keys.shape[1] != values.shape[1]:
            raise ValueError(
                "Number of heads of keys, queries, and values must match."
                f"Got {keys.shape[1]}, {queries.shape[1]}, and {values.shape[1]} instead."
            )
        
        # check that head sizes match
        if keys.shape[2] != queries.shape[2] or keys.shape[2] != values.shape[2]:
            raise ValueError(
                "Head sizes of keys, queries, and values must match."
                f"Got {keys.shape[2]}, {queries.shape[2]}, and {values.shape[2]} instead."
            )


    def backward_check(
        self,
        sensitivity: np.ndarray,
        keys: np.ndarray,
        queries: np.ndarray,
        values: np.ndarray,
        *args, 
        **kwargs
    ):
        # check that dimensions match
        if len(sensitivity.shape) != 4:
            raise ValueError(
                "Sensitivity must be a 4D tensor of shape (batch_size, n_heads, head_dim, query_sequence_length)."
                f"Got {sensitivity.shape} instead."
            )
        
        # check that batch sizes match
        if sensitivity.shape[0] != keys.shape[0] or sensitivity.shape[0] != queries.shape[0] or sensitivity.shape[0] != values.shape[0]:
            raise ValueError(
                "Batch sizes of sensitivity, keys, queries, and values must match."
                f"Got {sensitivity.shape[0]}, {keys.shape[0]}, {queries.shape[0]}, and {values.shape[0]} instead."
            )
        
        # check that number of heads matches
        if sensitivity.shape[1] != keys.shape[1] or sensitivity.shape[1] != queries.shape[1] or sensitivity.shape[1] != values.shape[1]:
            raise ValueError(
                "Number of heads of sensitivity, keys, queries, and values must match."
                f"Got {sensitivity.shape[1]}, {keys.shape[1]}, {queries.shape[1]}, and {values.shape[1]} instead."
            )
        
        # check that head sizes match
        if sensitivity.shape[2] != keys.shape[2] or sensitivity.shape[2] != queries.shape[2] or sensitivity.shape[2] != values.shape[2]:
            raise ValueError(
                "Head sizes of sensitivity, keys, queries, and values must match."
                f"Got {sensitivity.shape[2]}, {keys.shape[2]}, {queries.shape[2]}, and {values.shape[2]} instead."
            )


    def calculate_attention_scores(
        self,
        keys: np.ndarray,
        queries: np.ndarray,
        *args,
        **kwargs
    ) -> np.ndarray:
        """
        Calculate attention scores from keys and queries.

        Parameters
        ----------
        keys : np.ndarray
            Key matrix of shape (batch_size, n_heads, head_dim, key_sequence_length)
        queries : np.ndarray
            Query matrix of shape (batch_size, n_heads, head_dim, query_sequence_length)
        
        Returns
        -------
        np.ndarray
            Attention scores of shape (batch_size, n_heads, key_sequence_length, query_sequence_length)
        """
        # unwrap shapes
        _, _, head_size, key_sequence_length = keys.shape
        _, _, _, query_sequence_length = queries.shape

        # create views for matrix multiplication
        keys_view = keys.view().transpose(0, 1, 3, 2) # (batch_size, n_heads, key_sequence_length, head_size)
        queries_view = queries.view().transpose(0, 1, 2, 3) # (batch_size, n_heads, head_size, query_sequence_length)

        # calculate attention scores
        # (batch_size, n_heads, key_sequence_length, query_sequence_length)
        scores = np.matmul(queries_view, keys_view) / np.sqrt(head_size)

        # optionally mask future tokens
        # makes sense only for self-attention in decoder for auto-regressive tasks !!!
        if self.mask_future:
            # create an upper triangular mask
            mask = np.ones((key_sequence_length, query_sequence_length))
            mask = np.triu(mask, k=0).astype(bool)
            scores[:, :, mask] = -np.inf
        
        # apply softmax to get attention weights
        # (batch_size, n_heads, key_sequence_length, query_sequence_length)
        return self.softmax(scores)


    def forward(
        self,
        keys: np.ndarray,
        queries: np.ndarray,
        values: np.ndarray, 
        *args, 
        **kwargs
    ) -> np.ndarray:
        """
        Pass input data through the Attention Function and return the results.

        Parameters
        ----------
        keys : np.ndarray
            Key matrix of shape (batch_size, n_heads, head_dim, key_sequence_length)
        queries : np.ndarray
            Query matrix of shape (batch_size, n_heads, head_dim, query_sequence_length)
        values : np.ndarray
            Value matrix of shape (batch_size, n_heads, head_dim, key_sequence_length)
        
        Returns
        -------
        np.ndarray
            Output matrix of shape (batch_size, n_heads, head_dim, query_sequence_length)
        """
        # perform checks
        self.forward_check(keys, queries, values)

        # create views for matrix multiplication
        values_view = values.view() # (batch_size, n_heads, head_size, key_sequence_length)

        # calculate attention scores
        # (batch_size, n_heads, key_sequence_length, query_sequence_length)
        scores = self.calculate_attention_scores(keys, queries)        

        # calculate the output as a weighted sum of values
        # (batch_size, n_heads, head_size, query_sequence_length)
        attention_summary = np.matmul(values_view, scores)

        return attention_summary


    def backward(
        self,
        sensitivity: np.ndarray,
        scores: np.ndarray,
        keys: np.ndarray,
        queries: np.ndarray,
        values: np.ndarray,
        *args, 
        **kwargs
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Backward pass through the layer, calculating gradients and updating parameters."""
        # perform checks
        self.forward_check(keys, queries, values)
        self.backward_check(sensitivity, keys, queries, values)

        # create views for matrix multiplication
        keys_view = keys.view() # (batch_size, n_heads, head_size, key_sequence_length)
        values_view = values.view() # (batch_size, n_heads, head_size, key_sequence_length)

        queries_view = queries.view() # (batch_size, n_heads, head_size, query_sequence_length)
        sensitivity_view = sensitivity.view() # (batch_size, n_heads, head_size, query_sequence_length)

        # caclulate (key-query) score values
        # (batch_size, n_heads, key_sequence_length, query_sequence_length) 
        scores = self.calculate_attention_scores(keys, queries) 

        # calculate sensitivities for values
        # (batch_size, n_heads, head_size, key_sequence_length)
        values_sensitivity = np.matmul(sensitivity_view, scores.transpose(0, 1, 3, 2))

        # calculate sensitivities for scores
        # (batch_size, n_heads, key_sequence_length, query_sequence_length)
        scores_sensitivity = np.matmul(values_view.transpose(0, 1, 3, 2), sensitivity_view)

        return np.empty(0), np.empty(0), np.empty(0)