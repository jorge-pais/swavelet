# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.0
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 01 — Wavelet basics: analysis and reconstruction
#
# The shortest possible tour of `swavelet`. We take a one-second test signal,
# decompose it into wavelet channels with a **DoE** (Difference of Exponentials)
# wavelet, look at the per-channel coefficients, and reconstruct the signal
# exactly from them.
#
# Every wavelet in the package shares the same three-step interface:
#
# ```python
# w      = DoE(n_channels=..., dt=..., mu_max=...)   # construct
# coeffs = w(w.params, signal)                       # analysis
# recon  = w.reconstruct(w.params, coeffs)           # synthesis
# ```
#
# **Prerequisites:** `pip install swavelet matplotlib`

# %%
import jax.numpy as jnp
import matplotlib.pyplot as plt

from swavelet import DoE

# %% [markdown]
# ## A test signal
#
# One second at 1 kHz: a slow 3 Hz oscillation, plus a 40 Hz burst that only
# exists between 0.4 s and 0.6 s. The burst is the interesting part — a good
# wavelet decomposition should isolate it in the fine (fast) channels.

# %%
dt = 1e-3
t = jnp.arange(0, 1.0, dt)

slow = jnp.sin(2 * jnp.pi * 3 * t)
burst_env = ((t > 0.4) & (t < 0.6)).astype(float)
fast = 0.5 * jnp.sin(2 * jnp.pi * 40 * t) * burst_env
signal = slow + fast

plt.figure(figsize=(10, 2.5))
plt.plot(t, signal)
plt.title("Input signal: 3 Hz oscillation + 40 Hz burst (0.4–0.6 s)")
plt.xlabel("time (s)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Construct the wavelet
#
# Three numbers control the filter bank:
#
# - `n_channels`: total output channels. With `K = n_channels - 1` smoothing
#   scales you get `K` bandpass channels plus one lowpass residual.
# - `mu_max`: the coarsest time constant (in seconds). The finest scale is
#   `mu_max / c**(K-1)`.
# - `c`: the ratio between adjacent scales. `c=2` means each channel is
#   twice as slow as its finer neighbour.

# %%
K = 5  # smoothing scales
w = DoE(n_channels=K + 1, dt=dt, mu_max=0.1, c=2.0)

mus = w.time_scales()
print("Smoothing time constants (s):", [float(f"{mu:.4f}") for mu in mus])
print("Channel count (K bandpass + 1 lowpass):", w.n_channels)

# %% [markdown]
# ## Analysis: per-channel coefficients
#
# `w(w.params, signal)` returns an array of shape `(n_channels, T)`. Rows
# `0..K-1` are bandpass differences between adjacent scales
# (`ΔL_k = L(μ_k) f − L(μ_{k−1}) f`); the last row is the lowpass residual
# `L(μ_K) f`. Plotted as an image, this is a scalogram: fast content lights up
# the top rows, slow content the bottom rows.

# %%
coeffs = w(w.params, signal)
print("coeffs shape:", coeffs.shape)

row_labels = [f"bandpass ΔL, μ={float(mu):.3f}s" for mu in mus]
row_labels.append(f"lowpass L, μ={float(mus[-1]):.3f}s")

fig, ax = plt.subplots(figsize=(10, 4))
im = ax.imshow(
    coeffs,
    aspect="auto",
    cmap="RdBu_r",
    extent=[0, 1, -0.5, w.n_channels - 0.5],
    vmin=-jnp.max(jnp.abs(coeffs)),
    vmax=jnp.max(jnp.abs(coeffs)),
)
ax.set_yticks(range(w.n_channels), row_labels)
ax.set_xlabel("time (s)")
ax.set_title("DoE coefficients (scalogram)")
fig.colorbar(im, label="coefficient value")
plt.tight_layout()
plt.show()

# %% [markdown]
# Notice how the 40 Hz burst (0.4–0.6 s) dominates the fine bandpass rows,
# while the 3 Hz oscillation lives in the coarser rows and the lowpass residual.

# %% [markdown]
# ## Synthesis: perfect reconstruction
#
# The channels form a **telescoping sum**: the lowpass residual minus the sum
# of all bandpass differences gives the original signal back exactly (up to
# floating-point error). This is the "perfect reconstruction" property.

# %%
recon = w.reconstruct(w.params, coeffs)
err = recon - signal
print(f"max |reconstruction error| = {float(jnp.max(jnp.abs(err))):.2e}")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
ax1.plot(t, signal, label="original", lw=2)
ax1.plot(t, recon, "--", label="reconstructed", lw=1.5)
ax1.legend()
ax1.set_ylabel("amplitude")
ax1.set_title("Original vs reconstructed")
ax2.plot(t, err)
ax2.set_ylabel("error")
ax2.set_xlabel("time (s)")
ax2.set_title("Reconstruction error (note the ~1e-7 scale)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Where to go next
#
# - [02 — Scale covariance](02_scale_covariance.py): what happens when the
#   same event occurs at a different speed.
# - [03 — Spiking encoding](03_spiking_encoding.py): replace coefficients with
#   spike trains.
# - The `examples/` directory contains the full research benchmarks (dataset
#   loaders, threshold sweeps, NIR export to FPGA) that these notebooks
#   simplify.
