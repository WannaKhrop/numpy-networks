"""
Module contains different useful functions for the project.

Author: Ivan Khrop
Date: 24.08.2025
"""

from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import seaborn as sns
import pandas as pd

from typing import Callable

def show_error(error_history: dict[int, float]):
    """Display the progress of learning."""

    # show the progress
    plt.figure(figsize=(5, 5))

    # plot the results
    plt.plot(list(error_history.keys()), list(error_history.values()), label='Error Progress')

    # show the values
    plt.xlabel(xlabel="Amount of training rounds.")
    plt.ylabel(ylabel="Error value")
    plt.grid()

    # show legend
    plt.legend()
    plt.show()


def plot_decision_regions(
        X: np.ndarray, 
        y: np.ndarray, 
        classifier: Callable, 
        resolution: float = 0.02, 
        draw_samples:bool = True
    ):
    
    # setup marker generator and color map
    markers = ('s', 'x', 'o', '^', 'v')
    colors = ('red', 'blue', 'lightgreen', 'gray', 'cyan')
    cmap = ListedColormap(colors[:len(np.unique(y))])
    
    # plot the decision surface
    x1_min, x1_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    x2_min, x2_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx1, xx2 = np.meshgrid(np.arange(x1_min, x1_max, resolution), np.arange(x2_min, x2_max, resolution))
    
    points = np.array([xx1.ravel(), xx2.ravel()]).T
    Z = np.argmax(classifier(points), axis=1)
    Z = Z.reshape(xx1.shape)
    
    plt.contourf(xx1, xx2, Z, alpha=0.4, cmap=cmap)
    plt.grid(visible=True)
    plt.xlim(xx1.min(), xx1.max())
    plt.ylim(xx2.min(), xx2.max())
    
    # plot class samples
    if draw_samples:
        for idx, cl in enumerate(np.unique(y)):
            plt.scatter(x=X[y == cl, 0], y=X[y == cl, 1], alpha=0.8, color=cmap(idx), marker=markers[idx], label=cl)

    plt.show()


def plot_cofusion_matrix(matrix: np.ndarray):
    """Plot the confusion matrix."""
    plt.figure(figsize=(6,4))

    labels = list(range(matrix.shape[0]))

    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.show()


def draw_data(x: np.ndarray, y: np.ndarray):
    """Plot the data."""
    data = {'X1': x[:,0], 'X2': x[:,1], 'Y': y}
    data = pd.DataFrame(data)
    
    sns.scatterplot(data, x='X1', y='X2', style='Y', hue='Y', palette="Spectral")
    plt.legend()
    plt.show()


class CrossEntropyDataTramsformer:

    @staticmethod
    def transform(y: np.ndarray) -> np.ndarray:
        """
        Transform an array for cross entropy loss function.

        Parameters
        ----------
        y: np.ndarray
            Array to transform.

        Returns
        -------
        np.ndarray
            Matrix after transformation.
        """
        # collect all the unique values
        elems = set(y)
        
        # create a zero matrix to store the results
        new_y = np.zeros(shape=(len(y), len(elems)), dtype=float)

        # fill the matrix
        for elem in elems:
            new_y[:,elem] = (y == elem)
        
        return new_y


    @staticmethod
    def reverse_transform(y: np.ndarray) -> np.ndarray:
        """
        Transform an array back from cross entropy loss function to a single array.

        Parameters
        ----------
        y: np.ndarray
            Array to transform.

        Returns
        -------
        np.ndarray
            Matrix after transformation.
        """
        assert len(y.shape) == 2, "Matrix must have only 2 dimensions."

        return np.argmax(y, axis=1)
