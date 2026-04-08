# ThermDiff: Physics-Informed Diffusion Model for 3D IC Thermal Simulation

This repository implements **ThermDiff**, a conditional diffusion model for fast and accurate thermal prediction on 3D integrated circuits.

## Overview

ThermDiff reformulates steady-state thermal simulation as a conditional denoising problem. Given a 3D power density map, the model generates the corresponding temperature distribution through iterative DDIM sampling, achieving sub-0.4°C RMSE with 500–900× speedup over COMSOL FEM.

### Key Features

- **Conditional DDPM/DDIM framework** — power maps guide the reverse denoising process to produce physically-consistent temperature fields.
- **3D U-Net denoiser** with sinusoidal time embeddings, GroupNorm, SiLU activations, and residual bottleneck.
- **Exponential Moving Average (EMA)** for stable, high-quality inference.
- **DDIM accelerated sampling** — 50-step deterministic sampling (vs. 1000-step DDPM), enabling real-time deployment.

## Requirements

- Python 3.9+
- PyTorch 2.0+
- accelerate
- numpy, matplotlib, tqdm