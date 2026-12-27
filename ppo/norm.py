"""Running observation normalization with serialization and NumPy export."""

import numpy as np


class RunningMeanStd:
    """Tracks running per-feature mean and variance using Chan's parallel update."""

    def __init__(
        self,
        shape: tuple[int, ...] | int,
        epsilon: float = 1e-4,
        clip: float = 10.0,
        min_std: float = 1e-4,
    ):
        if isinstance(shape, int):
            shape = (shape,)
        self.shape = tuple(shape)
        self.mean = np.zeros(self.shape, dtype=np.float64)
        self.var = np.ones(self.shape, dtype=np.float64)
        self.count = float(epsilon)
        self.clip = float(clip)
        self.min_std = float(min_std)

    @property
    def std(self) -> np.ndarray:
        return np.maximum(np.sqrt(self.var + 1e-8), self.min_std)

    def update(self, x: np.ndarray) -> None:
        """Update running statistics from a batch of observations `(N, *shape)`."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == len(self.shape):
            arr = arr[None, ...]
        batch_count = arr.shape[0]
        if batch_count == 0:
            return
        batch_mean = np.mean(arr, axis=0)
        batch_var = np.var(arr, axis=0)
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean: np.ndarray, batch_var: np.ndarray, batch_count: int) -> None:
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * (self.count * batch_count / tot_count)
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = float(tot_count)

    def normalize(self, x: np.ndarray, update: bool = False) -> np.ndarray:
        """Optionally update stats, then return clipped float32 normalized observations."""
        if update:
            self.update(x)
        normed = (np.asarray(x, dtype=np.float64) - self.mean) / self.std
        return np.clip(normed, -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> dict:
        return {
            "shape": self.shape,
            "mean": self.mean.copy(),
            "var": self.var.copy(),
            "count": float(self.count),
            "clip": float(self.clip),
            "min_std": float(self.min_std),
        }

    def load_state_dict(self, state: dict) -> None:
        self.shape = tuple(state["shape"])
        self.mean = np.array(state["mean"], dtype=np.float64, copy=True)
        self.var = np.array(state["var"], dtype=np.float64, copy=True)
        self.count = float(state["count"])
        self.clip = float(state["clip"])
        self.min_std = float(state.get("min_std", 1e-4))
