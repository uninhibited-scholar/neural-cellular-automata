"""
Train a Neural Cellular Automaton to grow a target image from a single seed.

Usage:
    python train.py                          # defaults
    python train.py --steps 12000 --device mps
"""
import argparse
import os
import time

import torch
from PIL import Image
import numpy as np

from nca import NCA, Trainer, viz


def load_target(path: str, size: int, device: str) -> torch.Tensor:
    img = Image.open(path).convert("RGBA").resize((size, size), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def make_seed(n_channels: int, H: int, W: int, device: str) -> torch.Tensor:
    seed = torch.zeros(1, n_channels, H, W, device=device)
    seed[0, 3:, H // 2, W // 2] = 1.0
    return seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="assets/target.png")
    parser.add_argument("--size",   type=int,   default=40)
    parser.add_argument("--steps",  type=int,   default=8000)
    parser.add_argument("--batch",  type=int,   default=8)
    parser.add_argument("--out",    default="outputs")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    target = load_target(args.target, args.size, args.device)
    model  = NCA(n_channels=16, hidden=128).to(args.device)
    trainer = Trainer(model, target, batch=args.batch, device=args.device)
    seed   = make_seed(16, args.size, args.size, args.device)

    print(f"Training on '{args.target}'  size={args.size}  steps={args.steps}  device={args.device}")
    t0 = time.time()
    for i in range(args.steps):
        loss = trainer.step()
        if i % 500 == 0:
            elapsed = time.time() - t0
            print(f"  [{i:5d}/{args.steps}]  loss={loss:.5f}  ({elapsed:.0f}s)")

    model_path = os.path.join(args.out, "model.pt")
    torch.save(model.state_dict(), model_path)
    print(f"\nModel saved → {model_path}")

    print("Generating GIFs …")
    viz.make_grow_gif(model, seed,   steps=200, path=os.path.join(args.out, "grow.gif"))
    viz.make_repair_gif(model, seed, path=os.path.join(args.out, "repair.gif"))
    print("Done.")


if __name__ == "__main__":
    main()
