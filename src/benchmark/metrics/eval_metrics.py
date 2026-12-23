import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

def _validate_inputs(y_true: np.ndarray, y_score: np.ndarray, is_pixel: bool = False) -> tuple:
    """
    Validate and preprocess inputs for metrics calculation.
    
    Checks:
    - Input is not empty.
    - Dimensionality constraints:
        - Image-level: must be 1D arrays of shape (N,).
        - Pixel-level: must be 3D arrays of shape (N, H, W).
    - Original shape and dimension consistency between scores and true labels before flattening.
    - No NaN or Inf values in both true labels and prediction scores.
    - Binary labels (only 0 and 1).
    """
    try:
        y_true_arr = np.asarray(y_true)
        y_score_arr = np.asarray(y_score)
    except Exception as e:
        raise ValueError(f"Failed to convert inputs to NumPy arrays: {e}")

    # 1. Empty check
    if y_true_arr.size == 0 or y_score_arr.size == 0:
        raise ValueError("Input arrays cannot be empty.")

    # 2. Dimensionality checks
    if is_pixel:
        if y_true_arr.ndim != 3 or y_score_arr.ndim != 3:
            raise ValueError(
                f"Pixel-level inputs must be 3D arrays of shape (N, H, W), "
                f"got true labels ndim={y_true_arr.ndim}, scores ndim={y_score_arr.ndim}."
            )
    else:
        if y_true_arr.ndim != 1 or y_score_arr.ndim != 1:
            raise ValueError(
                f"Image-level inputs must be 1D arrays of shape (N,), "
                f"got true labels ndim={y_true_arr.ndim}, scores ndim={y_score_arr.ndim}."
            )

    # 3. Original shape consistency check (must match before flattening)
    if y_true_arr.shape != y_score_arr.shape:
        raise ValueError(
            f"Shape mismatch between true labels {y_true_arr.shape} and scores {y_score_arr.shape}."
        )

    # 4. NaN or Inf check (both y_true and y_score)
    if not np.all(np.isfinite(y_score_arr)):
        raise ValueError("Prediction scores contain NaN or Inf values.")
    if not np.all(np.isfinite(y_true_arr)):
        raise ValueError("Ground truth labels contain NaN or Inf values.")

    # 5. Binary label check (only 0 and 1)
    unique_labels = np.unique(y_true_arr)
    if not np.all(np.isin(unique_labels, [0, 1])):
        raise ValueError(
            f"Ground truth labels must be binary (0 and 1), got unique values: {unique_labels}"
        )

    # 6. Flatten for sklearn if pixel-level
    if is_pixel:
        y_true_arr = y_true_arr.reshape(-1)
        y_score_arr = y_score_arr.reshape(-1)

    return y_true_arr, y_score_arr


def compute_image_auroc(image_labels: np.ndarray, image_scores: np.ndarray) -> float:
    """
    Compute Image-level AUROC.
    
    Args:
        image_labels: Ground truth binary labels of shape (N,)
        image_scores: Predicted anomaly scores of shape (N,)
        
    Returns:
        float: AUROC score, or float('nan') if ground truth has only a single class.
    """
    y_true, y_score = _validate_inputs(image_labels, image_scores, is_pixel=False)

    unique_classes = np.unique(y_true)
    if len(unique_classes) < 2:
        return float('nan')

    return float(roc_auc_score(y_true, y_score))


def compute_image_ap(image_labels: np.ndarray, image_scores: np.ndarray) -> float:
    """
    Compute Image-level Average Precision (AP).
    
    Args:
        image_labels: Ground truth binary labels of shape (N,)
        image_scores: Predicted anomaly scores of shape (N,)
        
    Returns:
        float: Average Precision score.
    """
    y_true, y_score = _validate_inputs(image_labels, image_scores, is_pixel=False)
    return float(average_precision_score(y_true, y_score))


def compute_pixel_auroc(gt_masks: np.ndarray, anomaly_maps: np.ndarray) -> float:
    """
    Compute Pixel-level AUROC.
    
    Args:
        gt_masks: Ground truth binary masks of shape (N, H, W)
        anomaly_maps: Predicted pixel-level anomaly maps of shape (N, H, W)
        
    Returns:
        float: Pixel AUROC score, or float('nan') if ground truth has only a single class.
    """
    y_true, y_score = _validate_inputs(gt_masks, anomaly_maps, is_pixel=True)

    unique_classes = np.unique(y_true)
    if len(unique_classes) < 2:
        return float('nan')

    return float(roc_auc_score(y_true, y_score))


def compute_pixel_ap(gt_masks: np.ndarray, anomaly_maps: np.ndarray) -> float:
    """
    Compute Pixel-level Average Precision (AP).
    
    Args:
        gt_masks: Ground truth binary masks of shape (N, H, W)
        anomaly_maps: Predicted pixel-level anomaly maps of shape (N, H, W)
        
    Returns:
        float: Pixel AP score.
    """
    y_true, y_score = _validate_inputs(gt_masks, anomaly_maps, is_pixel=True)
    return float(average_precision_score(y_true, y_score))

