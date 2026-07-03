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
# # Spiking DoE encoder for the NIR2FPGA framework
#
# This notebook packages a 15-channel **Spiking Difference-of-Exponentials (DoE)**
# wavelet as a neuromorphic encoder for the NIR2FPGA pipeline. It:
#
# 1. Defines a 15-channel Spiking DoE wavelet with **fixed** (non-adaptive)
#    thresholds and loads **10 MIT-BIH ECG samples**.
# 2. Exports the **NIR graph** of the encoder plus the **spike** and
#    **membrane-voltage traces** for each sample.
# 3. Provides `spike_train_nrmse(...)`, which takes a spike train as input and
#    returns an nRMSE by reusing the reconstruction metrics from
#    `experiment_encoding_efficiency.py`.
#
# **Dependencies:** beyond the core `swavelet` install you need `matplotlib`
# (plots), and `wfdb` + `torch` (the MIT-BIH loader). Install with e.g.
# `pip install matplotlib wfdb torch`. The first dataset run downloads the
# MIT-BIH records from PhysioNet into `../mitbih`.

# %%
import sys
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import nir
import nirviz

# The MIT-BIH loader and the encoding-efficiency metrics live alongside this
# notebook in examples/; make sure that directory is importable.
EXAMPLES_DIR = Path.cwd() if (Path.cwd() / "mitbih_dataset.py").exists() else Path.cwd() / "examples"
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))
PROJECT_ROOT = EXAMPLES_DIR.parent

from swavelet import SpikingDoE
import mitbih_dataset
import experiment_encoding_efficiency as ee  # reused reconstruction metrics

# %% [markdown]
# ## Configuration
#
# MIT-BIH is sampled at 360 Hz; one 360-sample chunk is a 1-second window. The
# threshold is held **fixed** across all 15 channels (this overrides the
# adaptive default in `SpikingDoEWavelet`).

# %%
N_CHANNELS = 6
DT = 1.0 / 360               # MIT-BIH sampling period (s)
CHUNK_SIZE = 360             # 1 second at 360 Hz
THRESHOLD = 0.1             # fixed threshold, identical on every channel
N_SIGNALS = 10
SEED = 42

OUT_DIR = PROJECT_ROOT / "nir2fpga_export"
OUT_DIR.mkdir(exist_ok=True)

# %% [markdown]
# ## 1a. Define the 15-channel Spiking DoE wavelet
#
# Passing a scalar `threshold` makes the wavelet use that single value on every
# channel instead of the per-channel adaptive initialization.

# %%
wavelet = SpikingDoE(n_channels=N_CHANNELS, dt=DT, threshold=THRESHOLD, c = 2 ** 0.5)

readable = wavelet.get_readable_params()
print(f"Spiking DoE: {N_CHANNELS} channels, dt={DT:.6g}s")
print(f"  mu scales (s) : {np.asarray(readable['mus'])}")
print(f"  thresholds    : {np.asarray(readable['thresholds'])}")
print(f"  cascade depths: {readable['cascade_depths']}")

# %% [markdown]
# ## 1b. Load 10 MIT-BIH ECG samples
#
# We draw 10 chunks from the validation split and z-score normalize each, matching
# the preprocessing in `experiment_encoding_efficiency.load_eval_signals`.

# %%
def load_mitbih_signals(n_signals, seed=SEED):
    """Load and z-score normalize `n_signals` MIT-BIH validation chunks."""
    ds = mitbih_dataset.MITBIHDataset(
        PROJECT_ROOT / "mitbih",
        chunk_size=CHUNK_SIZE,
        split="val",
        val_fraction=0.2,
        seed=seed,
    )
    indices = np.random.default_rng(seed).choice(
        len(ds), size=min(n_signals, len(ds)), replace=False
    )
    signals = []
    for idx in indices:
        sig = np.array(ds[int(idx)], dtype=np.float64)
        std = sig.std()
        if std > 1e-8:
            sig = (sig - sig.mean()) / std
        signals.append(sig)
    return signals


signals = load_mitbih_signals(N_SIGNALS)
print(f"Loaded {len(signals)} signals of length {len(signals[0])}")

# %%
# Quick look at the first sample.
t_axis = np.arange(CHUNK_SIZE) * DT
plt.figure(figsize=(10, 3))
plt.plot(t_axis, signals[0])
plt.title("MIT-BIH sample 0 (z-scored)")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude (a.u.)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 2a. Export the NIR graph of the encoder
#
# `wavelet.to_nir()` builds the single-chain analysis graph
# (`Input → fanout Affine → LI bank → connectivity Affine → LIF → Output`) and
# `nir.write` serializes it for the NIR2FPGA toolchain.

# %%
nir_graph = wavelet.to_nir()
nir_path = OUT_DIR / "spiking_doe_15ch.nir"
nir.write(str(nir_path), nir_graph)

print(f"Wrote {nir_path}")
print("NIR nodes:")
for name, node in nir_graph.nodes.items():
    print(f"  {name:14s} {type(node).__name__}")

# %% [markdown]
# ### Visualize the NIR graph with NirViz
#
# [NirViz](https://github.com/open-neuromorphic/nirviz) renders the graph with
# graphviz (needs the system `dot` binary, e.g. `apt install graphviz`). We pass
# `orientation="horizontal"` explicitly — it also sidesteps a missing-style-key
# issue in nirviz 0.1.5 that trips the default draw direction.

# %%
viz = nirviz.visualize(nir_graph, orientation="horizontal")

# Persist a PNG alongside the .nir, then display inline.
viz_png = OUT_DIR / "spiking_doe_15ch_nirviz.png"
viz.viz_graph.render(viz_png.with_suffix(""), format="png", cleanup=True)
print(f"Wrote {viz_png}")

viz.show()

# %% [markdown]
# ## 2b. Export spike and membrane-voltage traces
#
# `wavelet(params, signal, return_trace=True)` returns both the `(2*n_channels, T)`
# spike trains and the matching membrane-potential traces. Rows are interleaved as
# `[pos_0, neg_0, pos_1, neg_1, ...]` (positive- and negative-going neuron per
# channel). We compute and archive them for all 10 samples.

# %%
jit_forward = jax.jit(lambda p, s: wavelet(p, s, return_trace=True))

all_spikes, all_traces = [], []
for sig in signals:
    spikes, traces = jit_forward(wavelet.params, jnp.asarray(sig))
    all_spikes.append(np.asarray(spikes))
    all_traces.append(np.asarray(traces))

all_spikes = np.stack(all_spikes)   # (N_SIGNALS, 2*N_CHANNELS, T)
all_traces = np.stack(all_traces)   # (N_SIGNALS, 2*N_CHANNELS, T)

traces_path = OUT_DIR / "spiking_doe_15ch_traces.npz"
np.savez_compressed(
    traces_path,
    signals=np.stack(signals),
    spikes=all_spikes,
    voltages=all_traces,
    dt=DT,
    threshold=THRESHOLD,
)
print(f"Wrote {traces_path}")
print(f"  signals  {np.stack(signals).shape}")
print(f"  spikes   {all_spikes.shape}")
print(f"  voltages {all_traces.shape}")

# %%
# Visualize sample 0: input, raster of positive-going spikes, and a voltage trace.
sample = 0
spikes0, traces0 = all_spikes[sample], all_traces[sample]

fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)

axes[0].plot(t_axis, signals[sample])
axes[0].set_ylabel("Input")
axes[0].set_title(f"Spiking DoE encoding — MIT-BIH sample {sample}")

for ch in range(N_CHANNELS):
    pos_times = t_axis[spikes0[2 * ch] > 0.5]
    axes[1].scatter(pos_times, np.full_like(pos_times, ch), s=4, color="k")
axes[1].set_ylabel("Channel (pos)")
axes[1].set_ylim(-1, N_CHANNELS)

axes[2].plot(t_axis, traces0[0], label="pos ch0 V(t)")
axes[2].axhline(THRESHOLD, color="r", ls="--", lw=0.8, label="threshold")
axes[2].set_ylabel("Membrane V")
axes[2].set_xlabel("Time (s)")
axes[2].legend(loc="upper right")

plt.tight_layout()
plt.savefig(OUT_DIR / "spiking_doe_15ch_sample0.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 3. nRMSE from a spike train
#
# `spike_train_nrmse` takes a spike train (`(2*n_channels, T)`, the same layout
# `wavelet(...)` and the trace export produce) and returns its normalized RMSE.
# It reuses the canonical per-spike decoupled reconstruction and the
# `_reconstruction_metrics` helper from `experiment_encoding_efficiency.py`; the
# only glue here is turning the provided spike train into per-channel event
# indices instead of re-running the encoder.
#
# The reference signal is required — it supplies both the least-squares targets
# for the reconstruction and the denominator (`signal_rms`) of the nRMSE.

# %%
def spike_train_nrmse(wavelet, spikes, reference_signal, dt=DT):
    """nRMSE of a spike train decoded with `wavelet`, against `reference_signal`.

    Args:
        wavelet: the SpikingDoE instance from step 1.
        spikes: `(2*n_channels, T)` spike train, rows interleaved
            `[pos_0, neg_0, pos_1, neg_1, ...]`.
        reference_signal: `(T,)` ground-truth signal that was encoded.
        dt: sampling period (s).

    Returns:
        The metrics dict from `ee._reconstruct_per_spike_decoupled`
        (keys include "nrmse", "rmse", "reals", "total_spikes", ...).
    """
    spikes = np.asarray(spikes)
    reference_signal = np.asarray(reference_signal, dtype=np.float64)
    K = wavelet.n_channels

    # Per-channel spike times from the provided train (mirrors ee._get_spike_indices,
    # but reads the given spikes instead of re-encoding the signal).
    idx_pos = [np.where(spikes[2 * k] > 0.5)[0] for k in range(K)]
    idx_neg = [np.where(spikes[2 * k + 1] > 0.5)[0] for k in range(K)]
    total_spikes = sum(len(p) + len(n) for p, n in zip(idx_pos, idx_neg))

    # Reconstruction targets = the analysis-stage bandpass outputs of the reference.
    analysis = wavelet._analysis
    bandpass_targets = np.asarray(analysis(analysis.params, jnp.asarray(reference_signal)))
    mu_recon = ee._get_per_channel_recon_tau(wavelet)

    return ee._reconstruct_per_spike_decoupled(
        reference_signal, idx_pos, idx_neg, total_spikes, dt, mu_recon,
        bandpass_targets, wavelet,
    )


# %%
# Evaluate the exported spike trains against their source signals.
print(f"{'sample':>6}  {'spikes':>7}  {'nrmse':>8}  {'rmse':>8}")
nrmses = []
for i, sig in enumerate(signals):
    res = spike_train_nrmse(wavelet, all_spikes[i], sig)
    nrmses.append(res["nrmse"])
    print(f"{i:6d}  {res['total_spikes']:7d}  {res['nrmse']:8.4f}  {res['rmse']:8.4f}")

print(f"\nnRMSE over {len(signals)} samples: "
      f"mean={np.mean(nrmses):.4f}  std={np.std(nrmses):.4f}")

# %%
