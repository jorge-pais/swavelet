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
# # 04 — Comparing the wavelets
#
# `swavelet` ships three scale-covariant wavelet families in both analog and
# spiking form, plus a few classic reference wavelets. This notebook compares
# the three main families: **DoG**, **DoT**, **DoE**
#
# 1. **Causality**: does the filter respond only to the past (streaming) or
#    also to the future (offline)?
# 2. **Reconstruction fidelity** on a test signal.
#
# | Wavelet | What it is | Causal | NIR export |
# |---------|------------|:------:|:----------:|
# | DoG | Difference of Gaussians | ✗ | ✗ |
# | DoT | Difference of time-causal limit kernels (cascade of leaky integrators) | ✓ | ✓ |
# | DoE | DoT with cascade depth 1 (single exponential per scale) — cheapest | ✓ | ✓ |

# %%
import jax.numpy as jnp
import matplotlib.pyplot as plt

from swavelet import DoE, DoG, DoT

# %% [markdown]
# ## Impulse responses: causality at a glance
#
# We feed a single impulse at t = 0.5 s through each wavelet and plot the
# per-channel responses. A **causal** filter reacts only *after* the impulse;
# a non-causal one also responds *before* it — which is fine offline, but
# impossible in a real-time stream.

# %%
dt = 1e-3
t = jnp.arange(0, 0.3, dt)
impulse = jnp.zeros_like(t).at[jnp.argmin(jnp.abs(t - t.mean()))].set(1.0)

wavelets = {
    "DoG (non-causal)": DoG(n_channels=4, dt=dt, sigma_max=0.05, c=2.0),
    "DoT (causal)": DoT(n_channels=4, dt=dt, mu_max=0.05, c=2.0),
    "DoE (causal, cheapest)": DoE(n_channels=4, dt=dt, mu_max=0.05, c=2.0),
}

fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
for ax, (name, w) in zip(axes, wavelets.items()):
    responses = w(w.params, impulse)
    for k in range(w.n_channels):
        ax.plot(t, responses[k] + 1.2 * k, lw=1.0)
    ax.axvline(t.mean() + dt / 2, color="k", ls=":", lw=1)
    ax.set_yticks([1.2 * k for k in range(w.n_channels)],
                  [f"ch {k}" for k in range(w.n_channels)])
    ax.set_ylabel("response (offset)")
    ax.set_title(name)
axes[0].annotate("impulse", xy=(0.5, axes[0].get_ylim()[1]), xytext=(0.52, 0.9),
                 textcoords="axes fraction", arrowprops={"arrowstyle": "->"})
axes[-1].set_xlabel("time (s)")
plt.tight_layout()
plt.show()

# %% [markdown]
# - **DoG** responds symmetrically around the impulse — it "sees" the future.
#   Great for offline analysis, unusable for streaming.
# - **DoT** and **DoE** respond only after the impulse and decay causally.
#   DoT's cascaded integrators give a smoother, more Gaussian-like kernel;
#   DoE's single exponential is the cheapest to compute and to export.

# %% [markdown]
# ## Reconstruction fidelity
#
# All three families reconstruct via the same telescoping sum. On a test
# signal (3 Hz + 40 Hz burst, as in notebook 01) all three should be exact up
# to floating-point error — the differences are in causality and cost, not
# fidelity.

# %%
signal = jnp.sin(2 * jnp.pi * 3 * t) + 0.5 * jnp.sin(2 * jnp.pi * 40 * t) * ((t > 0.4) & (t < 0.6))

print(f"{'wavelet':24s} {'max |recon error|':>18s}")
for name, w in wavelets.items():
    coeffs = w(w.params, signal)
    recon = w.reconstruct(w.params, coeffs)
    err = float(jnp.max(jnp.abs(recon - signal)))
    print(f"{name:24s} {err:18.2e}")

# %% [markdown]
# ## Choosing between them
#
# - **Offline, symmetric scale-space analysis** → **DoG**. Simple Gaussian
#   kernels, perfect reconstruction, but non-causal and not exportable to
#   neuromorphic hardware.
# - **Streaming with the full causal scale-space** → **DoT**. The
#   time-causal limit kernels approximate Gaussian smoothing arbitrarily well
#   as cascade depth grows; exportable to NIR.
# - **Streaming on a budget** → **DoE**. One exponential per scale: the
#   smallest NIR graph and the lightest spiking variant, at the price of a
#   less Gaussian kernel shape.
#
# The package also includes classic reference wavelets — `HaarWavelet`
# (discrete, pywt-based), `MorletWavelet` and `SzuWavelet` (CWT-style) — which
# share the same `w(params, signal)` / `reconstruct` interface and are useful
# as baselines.
#
# **Next:** [05 — Export to NIR](05_export_to_nir.py).

# %%
