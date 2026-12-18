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
# # 05 — Exporting to NIR
#
# [NIR](https://neuroir.org/) (Neuromorphic Intermediate Representation) is a
# common graph format for spiking neural networks: export once, run on any
# compatible neuromorphic hardware or simulator.
#
# Every causal wavelet in `swavelet` — analog `DoT`/`DoE` and spiking
# `SpikingDoT`/`SpikingDoE` — can export its analysis stage as a NIR graph
# with a single `to_nir()` call. This notebook exports a small spiking DoE
# encoder, inspects the graph, serializes it, and renders it.
#
# **Prerequisites:** `pip install swavelet nir` (plus `nirviz` and the
# system `dot` binary, e.g. `apt install graphviz`, for the optional render).

# %%
import nir

from swavelet import SpikingDoE

# %% [markdown]
# ## Build the encoder and export
#
# The same `SpikingDoE` from notebook 03 — four channels, 1 kHz sampling.

# %%
sw = SpikingDoE(n_channels=4, dt=1e-3, mu_max=0.05, c=2.0)
graph = sw.to_nir()

print("NIR nodes:")
for name, node in graph.nodes.items():
    print(f"  {name:14s} {type(node).__name__}")
print("\nNIR edges:")
for src, dst in graph.edges:
    print(f"  {src} -> {dst}")

# %% [markdown]
# The graph is a single chain:
#
# `Input → Affine (fanout) → LI bank (one leaky integrator per cascade stage,
# per scale) → Affine (±1 connectivity wiring adjacent scales into bandpass
# differences) → LIF (the spiking neurons) → Output`
#
# Everything in the wavelet — time constants, thresholds, polarities — is
# frozen into the node parameters, so the exported graph is a complete,
# self-contained encoder.

# %% [markdown]
# ## Serialize
#
# `nir.write` saves the graph to a `.nir` file (hdf5). The file is written to
# the current working directory.

# %%
nir_path = "spiking_doe_tutorial.nir"
nir.write(nir_path, graph)
print(f"Wrote {nir_path}")

# Read it back as a sanity check:
graph2 = nir.read(nir_path)
print("Read back nodes:", list(graph2.nodes.keys()))

# %% [markdown]
# ## Render the graph (optional)
#
# [NirViz](https://github.com/open-neuromorphic/nirviz) draws the graph with
# graphviz. We pass `orientation="horizontal"` explicitly — it also sidesteps
# a missing-style-key issue in nirviz 0.1.5 that trips the default draw
# direction.

# %%
try:
    import nirviz
except ImportError:
    print("nirviz not installed — skipping render (pip install nirviz, needs graphviz)")
else:
    viz = nirviz.visualize(graph, orientation="horizontal")
    viz.viz_graph.render("spiking_doe_tutorial_nirviz", format="png", cleanup=True)
    print("Wrote spiking_doe_tutorial_nirviz.png")
    viz.show()

# %% [markdown]
# ## Where to go next
#
# - `examples/export_to_nir.py` rebuilds the exact wavelet used in the paper
#   benchmarks and exports it.
# - `examples/nir2fpga_spiking_doe.py` takes a exported spiking DoE graph all
#   the way to an FPGA bitstream via the NIR toolchain.
