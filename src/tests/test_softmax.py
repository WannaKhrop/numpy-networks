from nn_project.activations.softmax import Softmax
import numpy as np

def test_softmax():
    # create a matrix
    shape = (2, 1, 3, 1, 2)
    matrix = np.array(
        [
            [
                [0, 1],
                [5, 1],
                [10, -100],
            ],
            [
                [1, 100],
                [1, 0],
                [1, -100],
            ],
        ]
    ).reshape(shape)

    # define the final answers
    forward_check_results = np.array(
        [
            [
                [0.000045, 0.5],
                [0.0067, 0.5],
                [0.9932, 0.0],
            ],
            [
                [0.3333, 1.0],
                [0.3333, 0.0],
                [0.3333, 0.0],
            ]
        ]
    ).reshape(shape)

    backward_check_results = np.zeros(matrix.shape).reshape(shape)
    sensitivity = np.ones(shape=matrix.shape).reshape(shape)

    # create a softmax function
    softmax = Softmax(
        axis_to_apply=2,
    )

    # check forward calculation
    forward_result = softmax(matrix)
    difference = np.linalg.norm(forward_result - forward_check_results)

    assert difference < 1e-3, "Incorrect forward function result !!!"

    # check the backward calcilations
    backward_results = softmax.backward(
        sensitivity=sensitivity,
        x=matrix
    )
    difference = np.linalg.norm(backward_results - backward_check_results)

    assert difference < 1e-3, "Incorrect backward function result !!!"
