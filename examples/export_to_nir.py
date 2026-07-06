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
# # Export the DoE wavelet to NIR
#
# A small companion to `experiment_encoding_efficiency.py`. It rebuilds the
# **same** Difference-of-Exponentials (DoE) wavelet that the experiment evaluates
# on MIT-BIH — reusing that script's own config and wavelet factory — then:
#
# 1. Serializes the encoder's **NIR graph** with `nir.write`.
# 2. Renders the graph with **nirviz**.
#
# **Dependencies** beyond the core `swavelet` install: `nir` (serialization) and
# `nirviz` (the plot; needs the system `dot` binary, e.g. `apt install graphviz`).

# %%
import sys
from pathlib import Path

import nir
import nirviz

# The experiment module lives alongside this notebook in examples/; make sure
# that directory is importable.
EXAMPLES_DIR = Path.cwd() if (Path.cwd() / "experiment_encoding_efficiency.py").exists() else Path.cwd() / "examples"
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))
PROJECT_ROOT = EXAMPLES_DIR.parent

import experiment_encoding_efficiency as ee  # reused config + wavelet factory

# %% [markdown]
# ## Configuration
#
# `WAVELET` selects which DoE variant to export: `"doe"` (non-spiking) or
# `"spiking_doe"`. The `DATASET` config fixes `dt`/`f_min`/`f_max`, and `C` is the
# scale ratio between adjacent channels — together these determine the channel
# count, exactly as in the experiment sweep.

# %%
WAVELET = "spiking_doe"            # "doe" (non-spiking) or "spiking_doe"
DATASET = "mitbih"        # "mitbih" or "speech"
C = 2 ** 0.5              # scale ratio between adjacent channels

# %% [markdown]
# ## 1. Rebuild the DoE wavelet from the experiment
#
# `ee.create_all_wavelets` is the experiment's own factory. We pull the named DoE
# out of it so the exported graph matches, parameter for parameter, what the
# encoding-efficiency table reports. The channel count `n = K + 1` is derived from
# `C` and the dataset's frequency range.

# %%
config = ee.get_dataset_config(DATASET)
wavelets, n_channels = ee.create_all_wavelets(
    C, config["dt"], config["f_min"], config["f_max"], config["chunk_size"],
)
wavelet, is_spiking = wavelets[WAVELET]

print(f"{WAVELET}: {n_channels} channels, dt={config['dt']:.6g}s, c={C:.4g}, spiking={is_spiking}")

# %% [markdown]
# ## 2. Export the NIR graph
#
# `wavelet.to_nir()` builds the single-chain analysis graph
# (`Input → fanout Affine → LI bank → connectivity Affine → Output`, plus a `LIF`
# stage for the spiking variant) and `nir.write` serializes it.

# %%
nir_graph = wavelet.to_nir()
stem = f"{WAVELET}_{n_channels}ch"
nir_path = EXAMPLES_DIR / f"{stem}.nir"
nir.write(str(nir_path), nir_graph)

print(f"Wrote {nir_path}")
print("NIR nodes:")
for name, node in nir_graph.nodes.items():
    print(f"  {name:14s} {type(node).__name__}")

# %% [markdown]
# ## 3. Visualize the NIR graph with nirviz
#
# [NirViz](https://github.com/open-neuromorphic/nirviz) renders the graph with
# graphviz. We pass `orientation="horizontal"` explicitly — it also sidesteps a
# missing-style-key issue in nirviz 0.1.5 that trips the default draw direction.

# %%
viz = nirviz.visualize(nir_graph, orientation="horizontal")

# Persist a PNG alongside the .nir, then display inline.
viz_png = EXAMPLES_DIR / f"{stem}_nirviz.png"
viz.viz_graph.render(viz_png.with_suffix(""), format="png", cleanup=True)
print(f"Wrote {viz_png}")

viz.show()

# %%
