from __future__ import annotations

import torch
import numpy as np
from PIL import Image


def to_rgb(x: torch.Tensor) -> np.ndarray:
    """(C, H, W) tensor → uint8 (H, W, 3) numpy array (alpha-composited on white)."""
    rgba = x[:4].clamp(0, 1).permute(1, 2, 0).detach().cpu().numpy()
    rgb = rgba[..., :3] * rgba[..., 3:] + (1 - rgba[..., 3:])
    return (rgb * 255).clip(0, 255).astype(np.uint8)


def _upscale(img: np.ndarray, min_px: int = 256) -> Image.Image:
    h, w = img.shape[:2]
    scale = max(1, min_px // min(h, w))
    pil = Image.fromarray(img)
    return pil.resize((w * scale, h * scale), Image.NEAREST)


@torch.no_grad()
def make_grow_gif(model, seed: torch.Tensor, steps: int = 180, path: str = "grow.gif") -> None:
    """Record the growth from a single seed cell."""
    model.eval()
    x = seed.clone()
    frames: list[Image.Image] = []
    for i in range(steps):
        x = model(x)
        if i % 2 == 0:
            frames.append(_upscale(to_rgb(x[0])))

    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0, duration=40)
    print(f"  → {path} ({len(frames)} frames)")


@torch.no_grad()
def make_repair_gif(
    model, seed: torch.Tensor, grow_steps: int = 120, repair_steps: int = 100,
    path: str = "repair.gif"
) -> None:
    """Grow to completion, erase a chunk, record self-repair."""
    model.eval()
    x = seed.clone()
    frames: list[Image.Image] = []

    # Growth phase
    for _ in range(grow_steps):
        x = model(x)
        frames.append(_upscale(to_rgb(x[0])))

    # Damage: zero a 8×8 patch in the centre
    H, W = x.shape[2], x.shape[3]
    cy, cx = H // 2, W // 2
    x = x.clone()
    x[:, :, cy - 6 : cy + 6, cx - 6 : cx + 6] = 0.0
    for _ in range(8):          # hold the damaged frame visually
        frames.append(_upscale(to_rgb(x[0])))

    # Repair phase
    for _ in range(repair_steps):
        x = model(x)
        frames.append(_upscale(to_rgb(x[0])))

    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0, duration=40)
    print(f"  → {path} ({len(frames)} frames)")
