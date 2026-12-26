import numpy as np
import torch
from typing import Dict, Any, Optional, Sequence
from .base import BaseModel
from anomalib.models.image.padim.torch_model import PadimModel

class PaDiMAdapter(BaseModel):
    """
    PaDiM adapter implementing BaseModel using Anomalib 2.9.1 pure PyTorch PadimModel.
    Supports fit(), fit_batches(), and predict() with ImageNet normalization, seed control,
    and proper tensor/shape conversions.
    """

    def __init__(
        self,
        device: str = "cpu",
        backbone: str = "resnet18",
        layers: Optional[Sequence[str]] = None,
        pre_trained: bool = True,
        n_features: Optional[int] = None,
        seed: int = 42,
        **kwargs: Any
    ) -> None:
        super().__init__(device=device, **kwargs)
        self.backbone = backbone
        self.layers = list(layers) if layers is not None else ["layer1", "layer2", "layer3"]
        self.pre_trained = pre_trained
        self.n_features = n_features
        self.seed = seed

        # Set seed for random feature index generation without affecting external random state globally permanently,
        # or use torch.random.fork_rng().
        with torch.random.fork_rng():
            torch.manual_seed(self.seed)
            self.model = PadimModel(
                backbone=self.backbone,
                layers=self.layers,
                pre_trained=self.pre_trained,
                n_features=self.n_features,
            ).to(self.device)

        self.model.eval()

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1))

    def register_buffer(self, name: str, tensor: torch.Tensor) -> None:
        setattr(self, name, tensor)

    def _preprocess(self, images: np.ndarray) -> torch.Tensor:
        if isinstance(images, np.ndarray):
            tensor = torch.from_numpy(images).float()
        else:
            tensor = torch.tensor(images, dtype=torch.float32)

        if tensor.ndim == 4 and tensor.shape[3] in [1, 3]:
            tensor = tensor.permute(0, 3, 1, 2)
        elif tensor.ndim == 3 and tensor.shape[2] in [1, 3]:
            tensor = tensor.unsqueeze(0).permute(0, 3, 1, 2)

        tensor = tensor.to(self.device)
        tensor = (tensor - self.mean) / self.std
        return tensor

    def fit(self, train_data: Any) -> None:
        self.model.train()
        self.model.memory_bank = []

        if isinstance(train_data, np.ndarray):
            batch_size = 32
            for i in range(0, len(train_data), batch_size):
                batch = train_data[i : i + batch_size]
                tensor_batch = self._preprocess(batch)
                with torch.no_grad():
                    self.model(tensor_batch)
        else:
            for batch in train_data:
                tensor_batch = self._preprocess(batch)
                with torch.no_grad():
                    self.model(tensor_batch)

        if len(self.model.memory_bank) == 0:
            raise ValueError("Memory bank is empty. Cannot perform PaDiM fit.")

        self.model.fit()
        self.model.eval()

    def fit_batches(self, train_batches: Any) -> None:
        self.model.train()
        self.model.memory_bank = []

        for batch in train_batches:
            if batch is None or len(batch) == 0:
                continue
            tensor_batch = self._preprocess(batch)
            with torch.no_grad():
                self.model(tensor_batch)

        if len(self.model.memory_bank) == 0:
            raise ValueError("Memory bank is empty. Cannot perform PaDiM fit.")

        self.model.fit()
        self.model.eval()

    def predict(self, test_data: Any) -> Dict[str, np.ndarray]:
        if not hasattr(self.model, "gaussian") or self.model.gaussian.mean is None:
            raise RuntimeError("PaDiM model has not been fitted yet. Call fit() or fit_batches() before predict().")
        if isinstance(self.model.gaussian.mean, torch.Tensor) and self.model.gaussian.mean.numel() == 0:
            raise RuntimeError("PaDiM model has not been fitted yet. Call fit() or fit_batches() before predict().")

        self.model.eval()
        tensor_test = self._preprocess(test_data)

        with torch.inference_mode():
            predictions = self.model(tensor_test)

        pred_scores = predictions.pred_score.cpu().numpy().astype(np.float32)
        anomaly_maps = predictions.anomaly_map.cpu().numpy().astype(np.float32)

        if pred_scores.ndim == 2 and pred_scores.shape[1] == 1:
            pred_scores = pred_scores.squeeze(1)

        if anomaly_maps.ndim == 4 and anomaly_maps.shape[1] == 1:
            anomaly_maps = anomaly_maps.squeeze(1)

        return {
            "image_scores": pred_scores,
            "anomaly_maps": anomaly_maps,
        }
