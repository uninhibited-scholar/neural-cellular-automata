# Neural Cellular Automata

> *What if the laws of a universe were a neural network?*

<p align="center">
  <img src="outputs/grow.gif" width="200" alt="NCA growing a heart"/>
  &nbsp;&nbsp;&nbsp;
  <img src="outputs/repair.gif" width="200" alt="NCA self-repairing"/>
</p>
<p align="center">
  <em>Left: a single cell grows into the target pattern.&nbsp;&nbsp;Right: the pattern self-repairs after damage.</em>
</p>

---

## Background

In 1970, John Conway devised a cellular automaton governed by four rules:

| Condition | Outcome |
|-----------|---------|
| Live cell, < 2 live neighbours | Dies (underpopulation) |
| Live cell, 2–3 live neighbours | Survives |
| Live cell, > 3 live neighbours | Dies (overcrowding) |
| Dead cell, exactly 3 live neighbours | Born |

From these four lines, arbitrarily complex structures emerge — gliders, oscillators, and entire Turing-complete computers.

**This project asks:** what happens when you replace the four hand-written rules with a learned neural network?

The answer, discovered by [Mordvintsev et al. (2020)](https://distill.pub/2020/growing-ca/), is surprising: the network learns to grow a target image from a *single living cell*, and — without being explicitly trained to do so — develops the ability to **self-repair** when part of the pattern is destroyed.

---

## How it works

Each cell holds a **16-channel state vector** (4 visible RGBA channels + 12 hidden).

```
       ┌──────────────────────────────────────┐
       │  Perception (fixed Sobel + identity) │
       │   depthwise conv — no learned params │
       └──────────────┬───────────────────────┘
                      │  48 channels (3 × 16)
       ┌──────────────▼───────────────────────┐
       │  Update rule  (learned)              │
       │   Conv 48→128→16  (1×1, ReLU)        │
       └──────────────┬───────────────────────┘
                      │  Δstate
              x  ←  x + Δstate · fire_mask
```

- **Perception**: each cell sees itself and its eight neighbours via Sobel-x, Sobel-y, and identity filters — no learned parameters here.
- **Update rule**: a tiny MLP (two 1×1 convolutions, ~20k parameters total) maps the perceived state to a state update.
- **Stochastic firing**: each cell applies the update independently with probability 0.5, making the automaton robust to asynchronous and partial updates.
- **Alive masking**: a cell only lives if it has at least one alive neighbour (alpha > 0.1 in a 3×3 window).

Training uses a **replay pool** of 1 024 grid states at various growth stages. Each batch is sampled from the pool, run forward for 64–96 steps, compared against the target with MSE loss, and written back. This prevents the network from specialising to any single growth stage.

---

## Quickstart

```bash
git clone https://github.com/uninhibited-scholar/neural-cellular-automata
cd neural-cellular-automata
pip install -r requirements.txt

# (optional) generate your own target image
python make_target.py

# train — takes ~8 min on CPU, ~1 min on MPS/CUDA
python train.py --steps 8000 --device cpu

# outputs/grow.gif   — growth animation
# outputs/repair.gif — damage + self-repair animation
```

Use `--device mps` on Apple Silicon or `--device cuda` on NVIDIA.

---

## Results

| | |
|---|---|
| **Growth** | Single seed → full pattern in ~120 steps |
| **Self-repair** | 8×8 patch erased; restored in ~60 steps |
| **Model size** | ~20 k parameters |
| **Training** | 8 000 steps, ~8 min (CPU) |

---

## Why this matters

Conway's Game of Life demonstrates that **simple local rules can produce global complexity** — a Turing machine can be built inside it purely from gliders and oscillators.

NCA takes this one step further: the local rule is itself *learned from data*. The network discovers that robust, self-repairing growth is the only stable solution to the training objective. No repair mechanism is ever specified — it emerges from the gradient.

This mirrors something happening at a much larger scale in large language models: capabilities like in-context learning, chain-of-thought reasoning, and tool use were never explicitly programmed. They *emerged* from next-token prediction on enough text. The geometry is different, but the principle is the same — **sufficiently optimised local rules produce global structure that was never written down**.

---

## Reference

Mordvintsev, A., Randazzo, E., Niklasson, E., & Levin, M. (2020).  
**Growing Neural Cellular Automata.** *Distill.*  
https://distill.pub/2020/growing-ca/

---

## License

MIT
