import torch
import torch.nn as nn
import torch.nn.functional as F


class NCA(nn.Module):
    """
    Neural Cellular Automaton (Mordvintsev et al., 2020).

    Each cell holds a 16-channel state vector (RGBA + 12 hidden).
    Perception: identity + Sobel-x + Sobel-y applied depthwise.
    Update rule: a tiny 2-layer MLP (1×1 convolutions).
    Stochastic firing: each cell updates with probability `fire_rate`
    so the automaton is robust to asynchronous / partial updates.
    """

    def __init__(self, n_channels: int = 16, hidden: int = 128, fire_rate: float = 0.5):
        super().__init__()
        self.n_channels = n_channels
        self.fire_rate = fire_rate

        identity = torch.zeros(3, 3)
        identity[1, 1] = 1.0
        sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
        sobel_y = sobel_x.T.contiguous()
        kernel = torch.stack([identity, sobel_x, sobel_y])           # (3, 3, 3)
        kernel = kernel.unsqueeze(1).repeat(n_channels, 1, 1, 1)     # (3C, 1, 3, 3)
        self.register_buffer("kernel", kernel)

        self.fc1 = nn.Conv2d(3 * n_channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, n_channels, 1, bias=False)
        nn.init.zeros_(self.fc2.weight)

    # ------------------------------------------------------------------
    def _alive(self, x: torch.Tensor) -> torch.Tensor:
        return F.max_pool2d(x[:, 3:4], 3, stride=1, padding=1) > 0.1

    def _perceive(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.kernel, padding=1, groups=self.n_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pre_alive = self._alive(x)

        dx = self.fc2(F.relu(self.fc1(self._perceive(x))))

        if self.training:
            fire = torch.rand(x.shape[0], 1, *x.shape[2:], device=x.device) <= self.fire_rate
            dx = dx * fire.float()

        x = x + dx
        x = x * (pre_alive & self._alive(x)).float()
        # clamp hidden channels to prevent unbounded growth → NaN
        x = torch.cat([x[:, :4], x[:, 4:].clamp(-5.0, 5.0)], dim=1)
        return x
