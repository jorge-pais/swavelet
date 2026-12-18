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
# # 03 — Spiking encoding
#
# The spiking wavelets replace analog coefficients with **spike trains**: each
# channel is encoded by a pair of leaky integrate-and-fire (LIF) neurons, one
# for positive and one for negative deflections. The result is an event-driven
# encoding of the signal — sparse spikes instead of dense samples — that can be
# deployed directly to neuromorphic hardware (see notebook 05).
#
# We will:
#
# 1. Encode a test signal with `SpikingDoE` and plot the spike raster.
# 2. Sweep the spiking threshold and watch the trade-off between spike count
#    (energy/bandwidth) and reconstruction fidelity.
# 3. Decode the signal back from spikes with a least-squares fit — the same
#    decoding scheme the benchmarks in `examples/` use.
#
# > **Note on decoding.** `SpikingDoE.reconstruct(params, spikes)` exists, but
# > decoding from spikes is inherently lossy (quantized, delayed), and the
# > research benchmarks fit the synthesis weights by least squares instead of
# > using the default ones. This notebook demonstrates that fitted decoding.

# %%
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

from swavelet import SpikingDoE

# %% [markdown]
# ## The test signal
#
# Same mixture as notebook 01: a 3 Hz oscillation plus a 40 Hz burst between
# 0.4 s and 0.6 s.

# %%
dt = 1e-3
t = jnp.arange(0, 1.0, dt)
signal = jnp.sin(2 * jnp.pi * 3 * t) + 0.5 * jnp.sin(2 * jnp.pi * 40 * t) * ((t > 0.4) & (t < 0.6))

# %% [markdown]
# ## Encoding to spikes
#
# `SpikingDoE` takes the same constructor arguments as `DoE`, plus an optional
# `threshold`. With `threshold=None` (the default) each channel gets an
# adaptive threshold derived from its time constant. Here we set one explicit
# threshold `θ = 1.0` for all channels: the adaptive default is lower and
# produces a much denser raster, which is harder to read.
#
# The output has shape `(2 * n_channels, T)`: rows are ordered
# `[pos_0, neg_0, pos_1, neg_1, ...]`, one row per physical neuron.

# %%
n_channels = 4
sw = SpikingDoE(n_channels=n_channels, dt=dt, mu_max=0.05, c=2.0, threshold=1.0)

spikes = sw(sw.params, signal)
print("spike train shape:", spikes.shape)
print("total spikes:", int(jnp.sum(spikes)), f"over {len(t)} samples "
      f"({100 * float(jnp.mean(spikes)):.1f}% of all neuron-samples)")

# %% [markdown]
# ## Spike raster
#
# Top: the inputs the neurons actually integrate. `__call__` prescales each
# channel's bandpass coefficient by `1/filter_norm` before encoding
# (`enable_normalization=True`), so the traces below are the raw coefficients
# from `get_spike_trains` multiplied by that prescale. Bottom: the emitted
# spikes. Positive-going deflections drive the `pos` neuron (blue),
# negative-going the `neg` neuron (red); a neuron fires when its integrated
# input crosses `θ`. The fine channels fire sparsely, concentrated around the
# 40 Hz burst (about two thirds of channel 0's spikes fall inside the
# 0.4–0.6 s window); the coarse channels and lowpass row carry most spikes,
# tracking the slow 3 Hz wave.

# %%
trains = sw.get_spike_trains(sw.params, signal)
bandpass_inputs = np.array(trains["bandpass_inputs"])

# `__call__` prescales each channel by 1/filter_norm before the neurons see it
# (enable_normalization=True); `get_spike_trains` returns the raw coefficients.
# Plot the prescaled inputs so the two panels correspond.
prescale = 1.0 / (np.array(sw._filter_norms) + 1e-10)
neuron_inputs = bandpass_inputs * prescale[:, None]
offset = 1.15 * float(np.abs(neuron_inputs).max())

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                               gridspec_kw={"height_ratios": [1, 1.4]})

for k in range(n_channels):
    ax1.plot(t, neuron_inputs[k] + offset * k, lw=0.8)
ax1.set_yticks([offset * k for k in range(n_channels)],
               [f"ch {k}" for k in range(n_channels)])
ax1.set_ylabel("neuron input per channel (offset)")
ax1.set_title("Inputs the neurons integrate (after normalization prescale)")

spike_times_pos, spike_times_neg = [], []
for k in range(n_channels):
    spike_times_pos.append(t[spikes[2 * k] > 0])
    spike_times_neg.append(t[spikes[2 * k + 1] > 0])

ax2.eventplot(spike_times_pos + spike_times_neg,
              lineoffsets=list(range(n_channels)) * 2,
              colors=["tab:blue"] * n_channels + ["tab:red"] * n_channels,
              linewidths=1.5)
ax2.set_yticks(range(n_channels),
               [f"ch {k} (pos blue / neg red)" for k in range(n_channels)])
ax2.set_ylim(-0.8, n_channels - 0.2)
ax2.set_xlabel("time (s)")
ax2.set_title("Spike raster")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Decoding: least-squares synthesis weights
#
# Synthesis uses the same telescoping equation as notebook 01,
#
# $$\hat f(t) = w_K\, x_K(t) - \sum_{k<K} w_k\, x_k(t),$$
#
# where `x_k` are the per-channel signals decoded from spikes
# (`channel_reconstruction_from_spikes`). Because spikes are quantized, the
# default unit weights are no longer optimal — so we **fit the weights** by
# least squares against the original signal. This is a simplified version of
# the per-spike lstsq decoding used in `examples/experiment_encoding_efficiency.py`.
#
# Error is measured as nRMSE after the first 100 ms (skipping the filter
# startup transient).

# %%
def decode_from_spikes(wavelet, params, spikes):
    """Decode spikes with lstsq-fitted telescoping weights. Returns (recon, weights)."""
    signed = spikes[0::2] - spikes[1::2]                    # (n_channels, T)
    channel_recons = wavelet.channel_reconstruction_from_spikes(params, signed)
    # Design matrix for f = w_K * x_K - sum_k w_k * x_k
    A = np.concatenate([-np.array(channel_recons[:-1]),
                        np.array(channel_recons[-1:])], axis=0).T
    tail = np.array(t) > 0.1
    weights, *_ = np.linalg.lstsq(A[tail], np.array(signal)[tail], rcond=None)
    return A @ weights, weights


def nrmse(recon, mask):
    s = np.array(signal)[mask]
    return float(np.linalg.norm(recon[mask] - s) / np.linalg.norm(s))


tail = np.array(t) > 0.1
recon, weights = decode_from_spikes(sw, sw.params, np.array(spikes))
print("fitted synthesis weights:", np.round(weights, 4))
print(f"nRMSE (t > 0.1 s): {nrmse(recon, tail):.3f}")

fig, ax = plt.subplots(figsize=(11, 3))
ax.plot(t, signal, label="original", lw=2)
ax.plot(t, recon, "--", label="decoded from spikes (lstsq weights)", lw=1.5)
ax.legend()
ax.set_xlabel("time (s)")
ax.set_title("Spike-based reconstruction at θ = 1.0")
plt.tight_layout()
plt.show()

# %% [markdown]
# The reconstruction tracks the original but is visibly lossy: spike
# quantization sets a noise floor, and with only 4 channels the fit is coarse.
# (The paper's benchmarks use 16 channels.) The interesting question is how
# this fidelity trades off against spike count.

# %% [markdown]
# ## The threshold trade-off
#
# The spiking threshold `θ` controls the trade-off between spike count
# (energy/bandwidth) and reconstruction fidelity. Since the constructor set
# `θ = 1.0` for every channel, we sweep `θ` directly and measure both.

# %%
thetas = [0.1, 0.5, 1.0, 2, 3, 4, 6]

counts, errors = [], []
for theta in thetas:
    params_m = dict(sw.params)
    params_m["log_threshold"] = jnp.log(jnp.ones(n_channels) * theta)

    spikes_m = np.array(sw(params_m, signal))
    recon_m, _ = decode_from_spikes(sw, params_m, spikes_m)

    counts.append(int(spikes_m.sum()))
    errors.append(nrmse(recon_m, tail))
    print(f"θ = {theta:g}: {counts[-1]:5d} spikes, nRMSE = {errors[-1]:.3f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
ax1.plot(thetas, counts, "o-")
ax1.set_yscale("log")
ax1.set_xlabel("threshold θ")
ax1.set_ylabel("total spike count")
ax1.set_title("Spike count vs threshold")
ax1.grid(True, which="both", alpha=0.3)

ax2.plot(thetas, errors, "o-", color="tab:red")
ax2.set_xlabel("threshold θ")
ax2.set_ylabel("nRMSE (t > 0.1 s)")
ax2.set_title("Reconstruction error vs threshold")
ax2.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.show()

# %% [markdown]
# Three regimes are visible:
#
# - **θ ≲ 0.5 — saturation.** The neurons fire on nearly every sample of the
#   preferred sign; the count plateaus (~3–4k spikes) and fidelity stops
#   improving (nRMSE ≈ 0.21). The extra spikes carry no extra information.
# - **θ ≈ 1 — the sweet spot.** The best fidelity for a moderate spike count
#   (1943 spikes, nRMSE 0.162).
# - **θ ≳ 2 — starvation.** Error grows monotonically as the spike train
#   thins; the fine channels fall silent first (channel 1 emits nothing at
#   θ = 2, only the lowpass row survives at θ = 4) and nRMSE approaches 1.
#
# Choosing θ is choosing where on this curve to operate.
#
# ## Where to go next
#
# - [04 — Comparing wavelets](04_wavelet_comparison.py): DoG vs DoT vs DoE.
# - [05 — Export to NIR](05_export_to_nir.py): deploy this encoder to
#   neuromorphic hardware.
# - `examples/experiment_threshold_sweep.py` runs this same sweep at research
#   scale (multiple datasets, per-spike least-squares decoding).

# %%
