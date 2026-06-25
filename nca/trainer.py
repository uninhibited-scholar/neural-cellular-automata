import numpy as np
import torch
import torch.nn.functional as F

from .model import NCA


class Trainer:
    """
    Pool-based training (Mordvintsev et al. §3.3).

    A replay pool stores grid states at various stages of growth.
    Each training step samples a mini-batch from the pool, runs the
    NCA forward for a random number of steps, computes loss against
    the target, and writes the resulting states back to the pool.
    The oldest / highest-loss entry is periodically replaced by a
    fresh seed to prevent the pool from drifting too far from t=0.
    """

    def __init__(
        self,
        model: NCA,
        target: torch.Tensor,
        pool_size: int = 1024,
        batch: int = 8,
        lr: float = 2e-3,
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.target = target.to(device)      # (1, 4, H, W)
        self.device = device
        self.batch = batch
        self._step_count = 0

        H, W = target.shape[2], target.shape[3]
        seed = self._make_seed(pool_size, H, W)
        self.pool = seed

        self.optim = torch.optim.Adam(model.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.MultiStepLR(
            self.optim, milestones=[2000], gamma=0.1
        )

    # ------------------------------------------------------------------
    def _make_seed(self, n: int, H: int, W: int) -> torch.Tensor:
        seed = torch.zeros(n, self.model.n_channels, H, W, device=self.device)
        seed[:, 3:, H // 2, W // 2] = 1.0
        return seed

    def _loss(self, x: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(x[:, :4].clamp(0, 1), self.target.expand(x.shape[0], -1, -1, -1))

    def step(self, n_steps_lo: int = 64, n_steps_hi: int = 96) -> float:
        idx = torch.randperm(len(self.pool), device=self.device)[: self.batch]
        x = self.pool[idx].clone()

        # Replace one entry with a fresh seed for stability
        H, W = x.shape[2], x.shape[3]
        fresh = self._make_seed(1, H, W)
        x[0] = fresh[0]

        n = int(np.random.randint(n_steps_lo, n_steps_hi + 1))
        self.model.train()
        for _ in range(n):
            x = self.model(x)

        loss = self._loss(x)
        if torch.isnan(loss):
            return float("nan")

        self.optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optim.step()
        self.scheduler.step()

        self.pool[idx] = x.detach()
        self._step_count += 1
        return loss.item()
