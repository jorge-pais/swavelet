# Tutorial notebooks

Short, self-contained introductions to `swavelet` — one concept per notebook,
synthetic signals, runs in under a minute on CPU. For the research benchmarks
(dataset loaders, threshold sweeps, FPGA export), see [`examples/`](../examples/).

The notebooks are [jupytext](https://jupytext.readthedocs.io/) percent-format
`.py` files: edit them as plain Python, or pair them with Jupyter
(`jupytext --pair notebooks/01_wavelet_basics.py`) to get an `.ipynb`.

## Notebooks

| # | Notebook | What it shows |
|---|----------|---------------|
| 01 | [Wavelet basics](01_wavelet_basics.py) | The shared `w(params, signal)` / `reconstruct` interface: encode a test signal, plot the per-channel coefficients (scalogram), reconstruct exactly. |
| 02 | [Scale covariance](02_scale_covariance.py) | The paper's core property: a time-stretched event shifts its representation a predictable number of channels; a coarser-scaled wavelet realigns it exactly. |
| 03 | [Spiking encoding](03_spiking_encoding.py) | `SpikingDoE`: spike rasters, the threshold vs. spike-count/fidelity trade-off, and least-squares decoding from spikes. |
| 04 | [Comparing wavelets](04_wavelet_comparison.py) | DoG vs DoT vs DoE: impulse responses (causality) and reconstruction fidelity; how to choose. |
| 05 | [Export to NIR](05_export_to_nir.py) | `to_nir()`: inspect, serialize, and render a spiking encoder graph for neuromorphic deployment. |

## Requirements

Core notebooks need `swavelet` + `matplotlib` (+ `jax`). Notebook 05 additionally
uses `nir`, and optionally `nirviz` with the system `dot` binary (graphviz) for
the graph render. Install everything with:

```bash
uv pip install -e '.[docs]'   # matplotlib, jupytext, nbconvert, ipykernel, nirviz
```

## Rendered site

The notebooks are executed and published to GitHub Pages by
[`.github/workflows/pages.yml`](../.github/workflows/pages.yml) on every push to
`main` that touches `notebooks/`. Live at <https://jegp.github.io/swavelet/>
once Pages is enabled in the repo settings (Source: "GitHub Actions").
To render locally:

```bash
jupytext --execute --output build/01_wavelet_basics.ipynb notebooks/01_wavelet_basics.py
jupyter-nbconvert --to html --output-dir site build/*.ipynb
```

Suggested order: 01 → 02 → 03 → 04 → 05.

## Acknowledgements

Please cite [our paper](https://ieeexplore.ieee.org/document/11463688):
```bibtex
@inproceedings{pedersen2026scalecovariant,
  title = {Scale-{{Covariant Spiking Wavelets}}},
  booktitle = {2026 {{IEEE International Conference}} on {{Acoustics}}, {{Speech}} and {{Signal Processing}} ({{ICASSP}})},
  author = {Pedersen, Jens Egholm and Lindeberg, Tony and Gerstoft, Peter},
  year = 2026,
  month = may,
  pages = {20347--20351},
  issn = {2379-190X},
  doi = {10.1109/ICASSP55912.2026.11463688},
  urldate = {2026-05-10},
}
```
