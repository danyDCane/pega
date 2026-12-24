import numpy as np
import torch
from typing import Dict, Any, Optional, Sequence
from .base import BaseModel
from anomalib.models.image.patchcore.torch_model import PatchcoreModel
from anomalib.models.components.sampling import KCenterGreedy

class PatchCoreAdapter(BaseModel):
    """
    PatchCore adapter implementing BaseModel using Anomalib 2.9.1 pure PyTorch PatchcoreModel.
    Supports fit(), fit_batches(), and predict() with ImageNet normalization and proper tensor conversions.
    """

    def __init__(
        self,
        device: str = "cpu",
        backbone: str = "resnet18",
        layers: Optional[Sequence[str]] = None,
        pre_trained: bool = True,
        num_neighbors: int = 9,
        sampling_ratio: float = 0.1,
        **kwargs: Any
    ) -> None:
        super().__init__(device=device, **kwargs)
        self.backbone = backbone
        self.layers = layers if layers is not None else ["layer2", "layer3"]
        self.pre_trained = pre_trained
        self.num_neighbors = num_neighbors
        self.sampling_ratio = sampling_ratio

        self.model = PatchcoreModel(
            layers=self.layers,
            backbone=self.backbone,
            pre_trained=self.pre_trained,
            num_neighbors=self.num_neighbors,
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
        self.model.embedding_store = []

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

        if not self.model.embedding_store:
            raise ValueError("No embeddings extracted during training.")

        embeddings = torch.cat(self.model.embedding_store, dim=0)
        self.model.embedding_store = []

        if self.sampling_ratio < 1.0 and embeddings.shape[0] > 0:
            sampler = KCenterGreedy(embedding=embeddings, sampling_ratio=self.sampling_ratio)
            coreset = sampler.sample_coreset()
            self.model.memory_bank = coreset.to(self.device)
        else:
            self.model.memory_bank = embeddings.to(self.device)

        self.model.eval()

    def fit_batches(self, train_batches: Any) -> None:
        self.model.train()
        self.model.embedding_store = []

        for batch in train_batches:
            if batch is None or len(batch) == 0:
                continue
            tensor_batch = self._preprocess(batch)
            with torch.no_grad():
                self.model(tensor_batch)

        if not self.model.embedding_store:
            raise ValueError("No embeddings extracted during training batches.")

        embeddings = torch.cat(self.model.embedding_store, dim=0)
        self.model.embedding_store = []

        if self.sampling_ratio < 1.0 and embeddings.shape[0] > 0:
            sampler = KCenterGreedy(embedding=embeddings, sampling_ratio=self.sampling_ratio)
            coreset = sampler.sample_coreset()
            self.model.memory_bank = coreset.to(self.device)
        else:
            self.model.memory_bank = embeddings.to(self.device)

        self.model.eval()

    def predict(self, test_data: Any) -> Dict[str, np.ndarray]:
        self.model.eval()
        tensor_test = self._preprocess(test_data)

        with torch.inference_mode():
            predictions = self.model(tensor_test)

        pred_scores = predictions.pred_score.cpu().numpy().astype(np.float32)
        anomaly_maps = predictions.anomaly_map.cpu().numpy().astype(np.float32)

        if anomaly_maps.ndim == 4 and anomaly_maps.shape[1] == 1:
            anomaly_maps = anomaly_maps.squeeze(1)

        return {
            "image_scores": pred_scores,
            "anomaly_maps": anomaly_maps,
        }

