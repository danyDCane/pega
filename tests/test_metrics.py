import numpy as np
import pytest
from benchmark.metrics import (
    compute_image_auroc,
    compute_image_ap,
    compute_pixel_auroc,
    compute_pixel_ap,
)

def test_metrics_normal_calculation():
    """Verify normal calculation of all four metrics with clear synthetic values."""
    # Image-level test data
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.4, 0.6, 0.9])

    auroc = compute_image_auroc(labels, scores)
    ap = compute_image_ap(labels, scores)

    assert isinstance(auroc, float)
    assert isinstance(ap, float)
    assert auroc == 1.0  # Perfect separation
    assert ap == 1.0     # Perfect precision-recall

    # Pixel-level test data
    masks = np.array([
        [[0, 0], [0, 0]],
        [[1, 1], [1, 1]]
    ]) # Shape: (2, 2, 2)
    maps = np.array([
        [[0.1, 0.2], [0.3, 0.4]],
        [[0.7, 0.8], [0.9, 1.0]]
    ]) # Shape: (2, 2, 2)

    pixel_auroc = compute_pixel_auroc(masks, maps)
    pixel_ap = compute_pixel_ap(masks, maps)

    assert isinstance(pixel_auroc, float)
    assert isinstance(pixel_ap, float)
    assert pixel_auroc == 1.0
    assert pixel_ap == 1.0

def test_image_length_mismatch_and_ndim():
    """Verify ValueError is raised for image-level shape mismatch or invalid ndim."""
    labels = np.array([0, 1, 1])
    scores = np.array([0.1, 0.9])

    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_image_auroc(labels, scores)

    # Invalid ndim (2D instead of 1D)
    labels_2d = np.array([[0, 1], [1, 0]])
    scores_2d = np.array([[0.1, 0.9], [0.2, 0.8]])
    with pytest.raises(ValueError, match="1D arrays"):
        compute_image_ap(labels_2d, scores_2d)

def test_pixel_shape_mismatch_and_ndim():
    """Verify ValueError is raised for pixel-level shape/ndim mismatch, including same total elements but different shapes."""
    masks = np.zeros((2, 4, 4), dtype=int) # total 32 elements
    maps = np.zeros((1, 8, 8), dtype=float)  # total 32 elements, but different original shape (2,4,4) vs (1,8,8)

    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_pixel_auroc(masks, maps)

    # Invalid ndim (2D instead of 3D)
    masks_2d = np.zeros((4, 8), dtype=int)
    maps_2d = np.zeros((4, 8), dtype=float)
    with pytest.raises(ValueError, match="3D arrays"):
        compute_pixel_ap(masks_2d, maps_2d)

def test_nan_or_inf_in_predictions_and_targets():
    """Verify ValueError is raised when predictions or ground truth contain NaN or Inf."""
    labels = np.array([0, 1])
    scores_nan = np.array([0.1, float('nan')])
    scores_inf = np.array([float('inf'), 0.5])

    with pytest.raises(ValueError, match="NaN or Inf"):
        compute_image_auroc(labels, scores_nan)

    with pytest.raises(ValueError, match="NaN or Inf"):
        compute_image_ap(labels, scores_inf)

    # Ground truth containing NaN
    labels_nan = np.array([0, float('nan')])
    with pytest.raises(ValueError, match="NaN or Inf"):
        compute_image_ap(labels_nan, np.array([0.1, 0.2]))

    # Pixel-level Inf in anomaly maps or NaN in masks
    masks = np.zeros((2, 2, 2), dtype=int)
    maps_inf = np.zeros((2, 2, 2), dtype=float)
    maps_inf[0, 0, 0] = float('inf')

    with pytest.raises(ValueError, match="NaN or Inf"):
        compute_pixel_auroc(masks, maps_inf)

    masks_nan = np.zeros((2, 2, 2), dtype=float)
    masks_nan[0, 0, 0] = float('nan')
    with pytest.raises(ValueError, match="NaN or Inf"):
        compute_pixel_ap(masks_nan, np.zeros((2, 2, 2)))

def test_single_class_auroc():
    """Verify that AUROC returns NaN when ground truth has only a single class."""
    labels_all_zeros = np.array([0, 0, 0])
    labels_all_ones = np.array([1, 1, 1])
    scores = np.array([0.1, 0.5, 0.9])

    assert np.isnan(compute_image_auroc(labels_all_zeros, scores))
    assert np.isnan(compute_image_auroc(labels_all_ones, scores))

    masks_all_zeros = np.zeros((2, 4, 4), dtype=int)
    maps = np.random.uniform(size=(2, 4, 4))
    assert np.isnan(compute_pixel_auroc(masks_all_zeros, maps))

def test_pixel_flattening_correctness():
    """Verify that multi-dimensional pixel arrays (N, H, W) are correctly flattened."""
    masks = np.array([
        [[0, 0], [0, 0]],
        [[1, 1], [1, 1]]
    ])
    maps = np.array([
        [[0.1, 0.2], [0.3, 0.4]],
        [[0.7, 0.8], [0.9, 1.0]]
    ])

    score_auroc = compute_pixel_auroc(masks, maps)
    score_ap = compute_pixel_ap(masks, maps)
    assert score_auroc == 1.0
    assert score_ap == 1.0

def test_empty_inputs():
    """Verify ValueError is raised when inputs are empty."""
    empty_arr = np.array([])

    with pytest.raises(ValueError, match="cannot be empty"):
        compute_image_auroc(empty_arr, empty_arr)

    with pytest.raises(ValueError, match="cannot be empty"):
        compute_pixel_ap(empty_arr, empty_arr)

def test_non_binary_ground_truth():
    """Verify ValueError is raised when ground truth labels are not binary (0 or 1)."""
    labels_invalid = np.array([0, 1, 2])
    scores = np.array([0.1, 0.5, 0.9])

    with pytest.raises(ValueError, match="must be binary"):
        compute_image_auroc(labels_invalid, scores)

    masks_invalid = np.array([
        [[0, 1], [2, 0]]
    ])
    maps = np.zeros((1, 2, 2))

    with pytest.raises(ValueError, match="must be binary"):
        compute_pixel_ap(masks_invalid, maps)

