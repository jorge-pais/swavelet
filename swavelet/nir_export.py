"""NIR export for the DoT family wavelets (and their spiking variants).

Both exports produce a single linear chain ending at one `nir.Output`:

- Non-spiking: ``Input -> fanout Affine -> LI bank -> connectivity Affine
  -> Output``. The connectivity Affine maps the LI bank's (K+1)-vec into the
  n_channels output: bandpass rows have ±1 pairs (`L_k - L_{k-1}`); the
  lowpass row is a single +1 on the coarsest scale.

The LI bank carries **K+1** channels, not K: the K smoothing scales plus one
*passthrough* channel (the last lane) that reproduces the raw signal `f`. The
leading bandpass is `Delta L_1 = L(mu_1) f - f` (see `dot.py.__call__`), and an
LI can only ever emit smoothed versions of its input, so `f` itself has to
re-enter the connectivity Affine somehow. It's currently routed through a 
degenerate LI lane with `tau` small enough that `alpha = exp(-dt/tau)` underflows and
the input factor `(1 - alpha)` is exactly 1. This keeps the export a strict linear chain,
which is what most hardware backends can ingest.

- Spiking: same skeleton with a multi-channel `LIF` between the
  connectivity Affine and the Output. Each channel's per-channel
  prescale factor is folded into the connectivity row's magnitude.
  A LIF only fires on positive threshold crossings while every analysis band is
  signed, so each channel becomes a **polarity pair** of neurons — one driven by
  `+x_k`, one by `-x_k` — stacked as `[pos_0, neg_0, ..., pos_K, neg_K]` to match
  `analyse`. The spiking export is therefore `2 * n_channels` wide.

Both require equal cascade depths across channels.
"""
from __future__ import annotations

import math

import numpy as np

_MAX_CASCADE_DEPTH = 10

# tau of the passthrough lane, as a fraction of dt. alpha = exp(-dt/tau) =
# exp(-100) ~ 3.7e-44, which is below the float32 normal floor, so the lane
# degenerates to v[n] = x[n]. Kept well below any plausible backend tau floor.
_PASSTHROUGH_TAU_FRACTION = 1e-2


def _passthrough_tau(dt):
    """`tau` for the raw-signal lane, verified to degenerate to a passthrough.

    The lane is only a passthrough if `alpha = exp(-dt/tau)` is negligible AND
    the input factor `(1 - alpha)` is exactly 1 in the consumer's arithmetic.
    Both are asserted here in float32 (the widest format a backend is likely to
    narrow to) so a bad `dt` fails loudly at export instead of silently turning
    the raw-signal tap into an extra smoothing scale.
    """
    dt = float(dt)
    if not dt > 0:
        raise ValueError(f"dt must be positive, got {dt}")
    tau = dt * _PASSTHROUGH_TAU_FRACTION
    alpha = math.exp(-dt / tau)
    if not alpha < float(np.finfo(np.float32).tiny):
        raise ValueError(
            f"passthrough lane does not degenerate: alpha={alpha:g} is not below "
            f"the float32 normal floor {float(np.finfo(np.float32).tiny):g}"
        )
    if np.float32(1.0) - np.float32(alpha) != np.float32(1.0):
        raise ValueError(
            f"passthrough lane input factor (1 - alpha) != 1 in float32 (alpha={alpha:g})"
        )
    return tau


def _validate(wavelet):
    max_depth = max(wavelet.cascade_depths)
    if max_depth >= _MAX_CASCADE_DEPTH:
        raise ValueError(
            f"NIR export rejects cascades of depth >= {_MAX_CASCADE_DEPTH} "
            f"(deeper cascades hit the alpha-stability floor and produce LI "
            f"taus that aren't numerically representable on most neuromorphic "
            f"targets); got cascade_depths={list(wavelet.cascade_depths)}"
        )
    if len(set(wavelet.cascade_depths)) > 1:
        raise ValueError(
            f"NIR export requires equal cascade depths across channels (one "
            f"multi-channel LI bank per stage); got "
            f"cascade_depths={list(wavelet.cascade_depths)}"
        )


def _connectivity_matrix(n_channels, prescale=None):
    """Build the (n_channels, K+1) connectivity matrix over the LI bank.

    Columns 0..K-1 are the K smoothing scales; column K is the passthrough lane
    carrying the raw signal `f` (see the module docstring). Row 0 is the leading
    bandpass `L_1 - f`, which is the only row touching the passthrough column;
    rows 1..K-1 are forward differences; row K is the lowpass tap. When
    `prescale` is given (one factor per output channel) it's folded into the row
    magnitudes.
    """
    K = n_channels - 1
    if prescale is None:
        prescale = np.ones(n_channels)
    conn = np.zeros((n_channels, K + 1))
    # Leading bandpass: Delta L_1 = L(mu_1) f - f.
    conn[0, 0] = float(prescale[0])
    conn[0, K] = -float(prescale[0])
    for k in range(1, K):
        conn[k, k - 1] = -float(prescale[k])
        conn[k, k] = float(prescale[k])
    conn[K, K - 1] = float(prescale[K])
    return conn


def _polarity_rows(conn):
    """Interleave `conn`'s rows into polarity pairs `[+row_0, -row_0, +row_1, ...]`.

    Mirrors `analyse`, which drives one neuron with `+x_k` and one with `-x_k`
    and stacks them in that order.
    """
    out = np.empty((2 * conn.shape[0], conn.shape[1]), dtype=conn.dtype)
    out[0::2] = conn
    out[1::2] = -conn
    return out


def _per_pair(values):
    """Repeat one per-channel value per neuron of its polarity pair."""
    return np.repeat(np.asarray(values, dtype=float), 2)


def _li_bank_nodes(wavelet, nir, source_name, cascade_mus):
    """Append fanout + multi-channel LI bank stages onto `nodes`/`edges`,
    returning the terminal node name and the populated dicts."""
    K = wavelet.n_channels - 1
    depth = wavelet.cascade_depths[0]
    width = K + 1  # K smoothing scales + the raw-signal passthrough lane
    tau_pass = _passthrough_tau(wavelet.dt)
    nodes: dict = {}
    edges: list = []

    nodes["fanout"] = nir.Affine(
        weight=np.ones((width, 1)), bias=np.zeros(width),
    )
    edges.append((source_name, "fanout"))

    prev = "fanout"
    for stage in range(depth):
        name = f"li_stage_{stage}"
        # The passthrough lane stays a passthrough at every cascade stage, so a
        # depth-N cascade still delivers f unsmoothed to the connectivity Affine.
        stage_taus = np.array(
            [float(cascade_mus[k][stage]) for k in range(K)] + [tau_pass]
        )
        nodes[name] = nir.LI(
            tau=stage_taus, r=np.ones(width), v_leak=np.zeros(width),
        )
        edges.append((prev, name))
        prev = name
    return prev, nodes, edges


# ---------------------------------------------------------------------------
# Non-spiking DoT (and DoE via inheritance)
# ---------------------------------------------------------------------------

def from_dot(wavelet):
    """Build a `nir.NIRGraph` for a non-spiking DoT/DoE wavelet."""
    import nir
    _validate(wavelet)

    nodes: dict = {}
    edges: list = []
    nodes["input"] = nir.Input(input_type={"input": np.array([1])})

    li_terminal, li_nodes, li_edges = _li_bank_nodes(
        wavelet, nir, "input", wavelet.cascade_mus,
    )
    nodes.update(li_nodes)
    edges.extend(li_edges)

    conn = _connectivity_matrix(wavelet.n_channels)
    nodes["connectivity"] = nir.Affine(
        weight=conn, bias=np.zeros(wavelet.n_channels),
    )
    edges.append((li_terminal, "connectivity"))

    nodes["output"] = nir.Output(
        output_type={"output": np.array([wavelet.n_channels])},
    )
    edges.append(("connectivity", "output"))

    return nir.NIRGraph(nodes=nodes, edges=edges, type_check=False)


# ---------------------------------------------------------------------------
# Spiking DoT (and SpikingDoE via inheritance)
# ---------------------------------------------------------------------------

def from_spiking_dot(wavelet):
    """Build a `nir.NIRGraph` for a spiking DoT/DoE wavelet."""
    import nir
    import jax.numpy as jnp
    _validate(wavelet)

    thresholds = np.asarray(jnp.exp(wavelet.params["log_threshold"]))
    mu_mem = np.asarray(jnp.exp(wavelet.params["log_mu_mem"]))
    if wavelet.enable_normalization and wavelet._filter_norms is not None:
        prescale = 1.0 / (np.asarray(wavelet._filter_norms) + 1e-10)
    else:
        prescale = np.ones(wavelet.n_channels)

    nodes: dict = {}
    edges: list = []
    nodes["input"] = nir.Input(input_type={"input": np.array([1])})

    li_terminal, li_nodes, li_edges = _li_bank_nodes(
        wavelet, nir, "input", wavelet._analysis.cascade_mus,
    )
    nodes.update(li_nodes)
    edges.extend(li_edges)

    n_out = 2 * wavelet.n_channels  # polarity pair per analysis channel
    conn = _polarity_rows(_connectivity_matrix(wavelet.n_channels, prescale=prescale))
    nodes["connectivity"] = nir.Affine(weight=conn, bias=np.zeros(n_out))
    edges.append((li_terminal, "connectivity"))

    nodes["lif"] = nir.LIF(
        tau=_per_pair(mu_mem),
        r=np.ones(n_out),
        v_leak=np.zeros(n_out),
        v_threshold=_per_pair(thresholds),
        v_reset=np.zeros(n_out),
    )
    edges.append(("connectivity", "lif"))

    nodes["output"] = nir.Output(output_type={"output": np.array([n_out])})
    edges.append(("lif", "output"))

    return nir.NIRGraph(nodes=nodes, edges=edges, type_check=False)
