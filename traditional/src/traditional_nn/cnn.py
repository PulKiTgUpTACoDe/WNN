"""PyTorch SimpleCNN baseline model and classifier wrapper."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class SimpleCNN(nn.Module):
    """Compact 2D CNN: Conv(1->16)->Pool -> Conv(16->32)->Pool -> FC(64)->FC(10)."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNNClassifier:
    """Clean train/predict wrapper around ``SimpleCNN``."""

    def __init__(
        self,
        num_classes: int = 10,
        epochs: int = 5,
        batch_size: int = 64,
        lr: float = 1e-3,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        if num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {num_classes}")
        if epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {epochs}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if lr <= 0:
            raise ValueError(f"lr must be > 0, got {lr}")

        self.num_classes = int(num_classes)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.seed = int(seed)
        self.device = torch.device(device)

        torch.manual_seed(self.seed)
        self.model = SimpleCNN(num_classes=self.num_classes).to(self.device)

    @staticmethod
    def _to_image_tensor(X: np.ndarray) -> torch.Tensor:
        """Validate ``(N, 784)`` float32 features and reshape into ``(N, 1, 28, 28)``."""
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 784:
            raise ValueError(f"Expected X of shape (N, 784), got {arr.shape}")
        return torch.from_numpy(np.ascontiguousarray(arr)).reshape(-1, 1, 28, 28)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "CNNClassifier":
        """Train ``SimpleCNN`` for ``self.epochs`` using Adam and CrossEntropyLoss."""
        x_tensor = self._to_image_tensor(X_train)
        y_arr = np.asarray(y_train, dtype=np.int64)
        if y_arr.ndim != 1 or y_arr.shape[0] != x_tensor.shape[0]:
            raise ValueError(
                f"Expected y of shape ({x_tensor.shape[0]},), got {y_arr.shape}"
            )
        if y_arr.size > 0 and (int(y_arr.min()) < 0 or int(y_arr.max()) >= self.num_classes):
            raise ValueError(
                f"Labels in y must be in [0, {self.num_classes - 1}], "
                f"got range [{int(y_arr.min())}, {int(y_arr.max())}]"
            )

        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)

        loader = DataLoader(
            TensorDataset(x_tensor, torch.from_numpy(np.ascontiguousarray(y_arr))),
            batch_size=self.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.seed),
        )
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        self.model.train()
        for _ in range(self.epochs):
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                loss = criterion(self.model(batch_x.to(self.device)), batch_y.to(self.device))
                loss.backward()
                optimizer.step()

        return self

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Predict class indices for all samples in ``X_test``."""
        x_tensor = self._to_image_tensor(X_test)
        if x_tensor.shape[0] == 0:
            return np.empty((0,), dtype=np.int64)

        eval_batch_size = max(self.batch_size, 256)
        preds: list[np.ndarray] = []

        self.model.eval()
        with torch.no_grad():
            for start in range(0, x_tensor.shape[0], eval_batch_size):
                batch_x = x_tensor[start : start + eval_batch_size].to(self.device)
                logits = self.model(batch_x)
                preds.append(logits.argmax(dim=1).cpu().numpy().astype(np.int64))

        return np.concatenate(preds, axis=0)

    def predict_scores(self, x_single: np.ndarray) -> list[float]:
        """Return softmax probabilities for a single 1D ``(784,)`` sample."""
        x_arr = np.asarray(x_single, dtype=np.float32)
        if x_arr.ndim != 1 or x_arr.shape[0] != 784:
            raise ValueError(f"Expected 1D sample of shape (784,), got {x_arr.shape}")

        x_tensor = self._to_image_tensor(x_arr[None, :]).to(self.device)
        self.model.eval()
        with torch.no_grad():
            probs = torch.softmax(self.model(x_tensor), dim=1)[0].cpu().tolist()
        return [float(p) for p in probs]

    def num_parameters(self) -> int:
        """Return total number of learnable parameters."""
        return int(sum(p.numel() for p in self.model.parameters()))

    def memory_bytes(self) -> int:
        """Return total bytes used by model parameters."""
        return int(sum(p.numel() * p.element_size() for p in self.model.parameters()))
