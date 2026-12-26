import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Dict, Any, Tuple, Optional, List

def select_visualization_samples(
    images: np.ndarray,
    labels: np.ndarray,
    masks: np.ndarray,
    scores: np.ndarray,
    num_samples: int = 8,
    seed: int = 42
) -> List[Dict[str, Any]]:
    """
    Select a balanced mix of normal (label=0) and anomaly (label=1) samples,
    or fallback if not enough of one class exist.
    """
    n_total = len(images)
    if n_total == 0:
        raise ValueError("Dataset or predictions are empty; cannot select visualization samples.")

    num_samples = min(num_samples, n_total)
    
    normal_indices = np.where(labels == 0)[0]
    anomaly_indices = np.where(labels == 1)[0]

    n_anomaly_target = num_samples // 2
    n_normal_target = num_samples - n_anomaly_target

    if len(anomaly_indices) < n_anomaly_target:
        n_normal_target = num_samples - len(anomaly_indices)
        n_anomaly_target = len(anomaly_indices)
    elif len(normal_indices) < n_normal_target:
        n_anomaly_target = num_samples - len(normal_indices)
        n_normal_target = len(normal_indices)

    rng = np.random.default_rng(seed)
    selected_normal = rng.choice(normal_indices, size=n_normal_target, replace=False).tolist() if n_normal_target > 0 and len(normal_indices) > 0 else []
    selected_anomaly = rng.choice(anomaly_indices, size=n_anomaly_target, replace=False).tolist() if n_anomaly_target > 0 and len(anomaly_indices) > 0 else []

    chosen_indices = set(selected_normal + selected_anomaly)
    if len(chosen_indices) < num_samples:
        remaining = [i for i in range(n_total) if i not in chosen_indices]
        additional_needed = num_samples - len(chosen_indices)
        if remaining:
            extra = rng.choice(remaining, size=min(additional_needed, len(remaining)), replace=False).tolist()
            chosen_indices.update(extra)

    final_indices = sorted(list(chosen_indices))
    
    samples = []
    for idx in final_indices:
        samples.append({
            "sample_index": int(idx),
            "image": images[idx],
            "label": int(labels[idx]),
            "mask": masks[idx],
            "score": float(scores[idx]),
        })
    return samples

def render_four_panel_visualization(
    image: np.ndarray,
    gt_mask: np.ndarray,
    anomaly_map: np.ndarray,
    score: float,
    label: int,
    sample_id: int,
    category: str,
    output_path: str,
    cmap: str = "jet",
    global_min: Optional[float] = None,
    global_max: Optional[float] = None
) -> str:
    """
    Render a 2x2 four-panel anomaly localization visualization:
    1. Original Image
    2. Ground Truth Mask
    3. Anomaly Heatmap
    4. Overlay (Heatmap over Original Image)

    Accepts optional global_min and global_max for consistent cross-sample normalization.
    """
    if image is None or len(image) == 0:
        raise ValueError("Invalid or empty image provided for visualization.")
    if anomaly_map is None or len(anomaly_map) == 0:
        raise ValueError(f"Missing or empty anomaly map for sample ID {sample_id}.")
    if gt_mask is None or len(gt_mask) == 0:
        raise ValueError(f"Missing or empty ground truth mask for sample ID {sample_id}.")

    if image.ndim == 3 and image.shape[2] in [1, 3]:
        h, w, c = image.shape
    elif image.ndim == 2:
        h, w = image.shape
        image = np.stack([image]*3, axis=-1)
        h, w, c = image.shape
    else:
        raise ValueError(f"Unexpected image shape: {image.shape}")

    if anomaly_map.shape != (h, w):
        map_img = Image.fromarray(anomaly_map.astype(np.float32))
        map_img = map_img.resize((w, h), Image.Resampling.BILINEAR)
        anomaly_map = np.array(map_img, dtype=np.float32)

    if gt_mask.shape != (h, w):
        mask_img = Image.fromarray((gt_mask * 255).astype(np.uint8))
        mask_img = mask_img.resize((w, h), Image.Resampling.NEAREST)
        gt_mask = (np.array(mask_img, dtype=np.float32) > 127).astype(np.uint8)

    label_str = "Anomaly" if label == 1 else "Normal"

    fig, axes = plt.subplots(2, 2, figsize=(10, 10), dpi=300)
    
    ax_orig = axes[0, 0]
    img_display = np.clip(image, 0.0, 1.0)
    ax_orig.imshow(img_display)
    ax_orig.set_title("1. Original Image", fontsize=12, fontweight="bold")
    ax_orig.axis("off")

    ax_mask = axes[0, 1]
    ax_mask.imshow(gt_mask, cmap="gray", vmin=0, vmax=1)
    ax_mask.set_title("2. Ground Truth Mask", fontsize=12, fontweight="bold")
    ax_mask.axis("off")

    # Consistent normalization bounds (global dataset bounds or local bounds fallback)
    vmin = float(global_min) if global_min is not None else float(anomaly_map.min())
    vmax = float(global_max) if global_max is not None else float(anomaly_map.max())
    if vmax <= vmin:
        vmax = vmin + 1e-5

    ax_map = axes[1, 0]
    im_heat = ax_map.imshow(anomaly_map, cmap=cmap, vmin=vmin, vmax=vmax)
    ax_map.set_title("3. Anomaly Heatmap", fontsize=12, fontweight="bold")
    ax_map.axis("off")
    fig.colorbar(im_heat, ax=ax_map, fraction=0.046, pad=0.04)

    ax_overlay = axes[1, 1]
    ax_overlay.imshow(img_display)
    
    norm_map = np.clip((anomaly_map - vmin) / (vmax - vmin), 0.0, 1.0)
    
    ax_overlay.imshow(norm_map, cmap=cmap, alpha=0.5, vmin=0.0, vmax=1.0)
    ax_overlay.set_title("4. Overlay", fontsize=12, fontweight="bold")
    ax_overlay.axis("off")

    suptitle = (
        f"Category: {category}  |  Sample ID: {sample_id}\n"
        f"Actual Label: {label_str}  |  Prediction Score: {score:.4f}"
    )
    fig.suptitle(suptitle, fontsize=14, fontweight="bold", y=0.96)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return output_path


