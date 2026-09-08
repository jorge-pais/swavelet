"""Tests for `to_nir` on the DoT/DoE family (spiking and non-spiking)."""

import numpy as np
import pytest

nir = pytest.importorskip("nir")

from swavelet import DoE, DoT, SpikingDoE, SpikingDoT


# --- Shared validation ---

class TestValidation:
    def test_rejects_cascade_depth_at_or_above_10(self):
        """to_nir refuses cascades whose stages exceed the alpha-stability floor."""
        w = DoT(n_channels=3, dt=0.01, mu_max=1.0, cascade_depth_max=9)
        # Bypass __init__ caps post-hoc to trip the export check.
        w.cascade_depths = [10, 10]
        w.cascade_mus = [
            list(w.cascade_mus[0]) + [w.cascade_mus[0][-1]],
            list(w.cascade_mus[1]) + [w.cascade_mus[1][-1]],
        ]
        with pytest.raises(ValueError, match="depth >= 10"):
            w.to_nir()

    def test_rejects_unequal_cascade_depths(self):
        """A single multi-channel LI bank can't pack unequal depths."""
        w = DoT(n_channels=3, dt=0.01, mu_max=1.0, cascade_depth_max=3)
        w.cascade_depths = [3, 2]
        w.cascade_mus = [w.cascade_mus[0], w.cascade_mus[1][:2]]
        with pytest.raises(ValueError, match="equal cascade depths"):
            w.to_nir()


# --- Non-spiking ---

class TestDoTNirExport:
    def _wav(self, **kwargs):
        return DoT(n_channels=4, dt=0.01, mu_max=1.0, cascade_depth_max=3, **kwargs)

    def test_returns_nirgraph(self):
        assert isinstance(self._wav().to_nir(), nir.NIRGraph)

    def test_single_input_and_output(self):
        g = self._wav().to_nir()
        inputs = [n for n, node in g.nodes.items() if isinstance(node, nir.Input)]
        outputs = [n for n, node in g.nodes.items() if isinstance(node, nir.Output)]
        assert len(inputs) == 1
        assert len(outputs) == 1

    def test_output_is_n_channels_wide(self):
        w = self._wav()
        g = w.to_nir()
        assert g.nodes["output"].output_type["output"].tolist() == [w.n_channels]

    def test_linear_chain(self):
        """Input -> fanout -> LI stages -> connectivity -> Output."""
        w = self._wav()
        depth = w.cascade_depths[0]
        g = w.to_nir()
        for name in ("input", "fanout", "connectivity", "output"):
            assert name in g.nodes
        for stage in range(depth):
            assert f"li_stage_{stage}" in g.nodes

    def test_one_li_bank_per_stage(self):
        w = self._wav()
        depth = w.cascade_depths[0]
        g = w.to_nir()
        li_nodes = [n for n, node in g.nodes.items() if isinstance(node, nir.LI)]
        assert len(li_nodes) == depth

    def test_li_bank_taus_match_per_stage(self):
        """Stage s of the LI bank carries tau = [cascade_mus[k][s] for k]."""
        w = self._wav()
        K = w.n_channels - 1
        g = w.to_nir()
        for stage in range(w.cascade_depths[0]):
            node = g.nodes[f"li_stage_{stage}"]
            expected = np.array([float(w.cascade_mus[k][stage]) for k in range(K)])
            # Lanes 0..K-1 are the smoothing scales; lane K is the passthrough.
            np.testing.assert_allclose(node.tau[:K], expected, rtol=1e-5)
            assert node.tau.shape == (K + 1,)

    def test_connectivity_matrix_structure(self):
        """Leading row = e_1; middle rows = forward differences; last row = e_K."""
        w = self._wav()
        K = w.n_channels - 1
        g = w.to_nir()
        W = g.nodes["connectivity"].weight
        assert W.shape == (w.n_channels, K + 1)
        # row 0: leading bandpass L_1 - f (the -1 is the passthrough lane)
        expected_lead = np.zeros(K + 1); expected_lead[0] = 1.0; expected_lead[K] = -1.0
        np.testing.assert_array_equal(W[0], expected_lead)
        # rows 1..K-1: forward differences, passthrough lane unused
        for k in range(1, K):
            expected = np.zeros(K + 1); expected[k - 1] = -1.0; expected[k] = 1.0
            np.testing.assert_array_equal(W[k], expected)
        # row K: lowpass = L_K
        expected_lp = np.zeros(K + 1); expected_lp[K - 1] = 1.0
        np.testing.assert_array_equal(W[K], expected_lp)
        # only the leading bandpass draws on the raw signal
        np.testing.assert_array_equal(W[1:, K], np.zeros(w.n_channels - 1))


class TestDoENirExport:
    def test_returns_nirgraph(self):
        w = DoE(n_channels=3, dt=0.01, mu_max=0.1)
        assert isinstance(w.to_nir(), nir.NIRGraph)

    def test_one_li_bank_only(self):
        """DoE has cascade depth 1 -> a single multi-channel LI stage."""
        w = DoE(n_channels=4, dt=0.01, mu_max=0.1)
        g = w.to_nir()
        li_nodes = [n for n, node in g.nodes.items() if isinstance(node, nir.LI)]
        assert len(li_nodes) == 1

    def test_li_bank_tau_matches_smoothing_scales(self):
        w = DoE(n_channels=3, dt=0.01, mu_max=0.1)
        K = w.n_channels - 1
        g = w.to_nir()
        node = g.nodes["li_stage_0"]
        expected = np.array([float(w.cascade_mus[k][0]) for k in range(K)])
        np.testing.assert_allclose(node.tau[:K], expected, rtol=1e-6)


# --- Spiking ---

class TestSpikingDoTNirExport:
    def _wav(self, **kwargs):
        return SpikingDoT(
            n_channels=4, dt=0.001, mu_max=1.0, cascade_depth_max=3, **kwargs
        )

    def test_returns_nirgraph(self):
        assert isinstance(self._wav().to_nir(), nir.NIRGraph)

    def test_linear_chain(self):
        """Input -> fanout -> LI stages -> connectivity -> LIF -> Output."""
        w = self._wav()
        g = w.to_nir()
        for name in ("input", "fanout", "connectivity", "lif", "output"):
            assert name in g.nodes
        for stage in range(w.cascade_depths[0]):
            assert f"li_stage_{stage}" in g.nodes

    def test_single_output_is_polarity_pair_wide(self):
        """One neuron per polarity per channel: 2 * n_channels."""
        w = self._wav()
        g = w.to_nir()
        outputs = [n for n, node in g.nodes.items() if isinstance(node, nir.Output)]
        assert len(outputs) == 1
        assert g.nodes["output"].output_type["output"].tolist() == [2 * w.n_channels]

    def test_one_multi_channel_lif(self):
        w = self._wav()
        g = w.to_nir()
        lifs = [(n, node) for n, node in g.nodes.items() if isinstance(node, nir.LIF)]
        assert len(lifs) == 1
        _, lif = lifs[0]
        assert lif.tau.shape == (2 * w.n_channels,)

    def test_lif_tau_matches_log_mu_mem(self):
        """Both neurons of a pair share the channel's membrane constant."""
        import jax.numpy as jnp
        w = self._wav()
        mu_mem = np.asarray(jnp.exp(w.params["log_mu_mem"]))
        g = w.to_nir()
        np.testing.assert_allclose(g.nodes["lif"].tau, np.repeat(mu_mem, 2), rtol=1e-6)

    def test_lif_thresholds_match_log_threshold(self):
        import jax.numpy as jnp
        w = self._wav()
        thr = np.asarray(jnp.exp(w.params["log_threshold"]))
        g = w.to_nir()
        np.testing.assert_allclose(
            g.nodes["lif"].v_threshold, np.repeat(thr, 2), rtol=1e-6
        )

    def test_connectivity_folds_prescale(self):
        """Each connectivity row's magnitude equals the channel's prescale."""
        w = self._wav()
        K = w.n_channels - 1
        prescale = 1.0 / (np.asarray(w._filter_norms) + 1e-10)
        g = w.to_nir()
        W = g.nodes["connectivity"].weight
        assert W.shape == (2 * w.n_channels, K + 1)
        # positive neurons sit on even rows; row 2k is channel k
        np.testing.assert_allclose(W[0, 0], prescale[0], rtol=1e-6)
        np.testing.assert_allclose(W[0, K], -prescale[0], rtol=1e-6)
        for k in range(1, K):
            np.testing.assert_allclose(W[2 * k, k - 1], -prescale[k], rtol=1e-6)
            np.testing.assert_allclose(W[2 * k, k], prescale[k], rtol=1e-6)
        np.testing.assert_allclose(W[2 * K, K - 1], prescale[K], rtol=1e-6)
        # every odd row is the exact negation of the even row above it
        np.testing.assert_allclose(W[1::2], -W[0::2], rtol=1e-12)

    def test_no_cubalif(self):
        """The minimal encoding uses plain LIF, not CubaLIF."""
        w = self._wav()
        g = w.to_nir()
        cubas = [n for n, node in g.nodes.items() if isinstance(node, nir.CubaLIF)]
        assert cubas == []


class TestSpikingDoENirExport:
    def test_returns_nirgraph(self):
        w = SpikingDoE(n_channels=4, dt=0.001, mu_max=0.05)
        assert isinstance(w.to_nir(), nir.NIRGraph)

    def test_one_li_bank_only(self):
        w = SpikingDoE(n_channels=4, dt=0.001, mu_max=0.05)
        g = w.to_nir()
        li_nodes = [n for n, node in g.nodes.items() if isinstance(node, nir.LI)]
        assert len(li_nodes) == 1

    def test_six_node_skeleton(self):
        """Input + fanout + 1 LI + connectivity + LIF + Output = 6 nodes."""
        w = SpikingDoE(n_channels=4, dt=0.001, mu_max=0.05)
        g = w.to_nir()
        assert len(g.nodes) == 6
        assert g.nodes["output"].output_type["output"].tolist() == [2 * w.n_channels]


# --- Raw-signal passthrough lane ---

class TestPassthroughLane:
    """The LI bank's last lane carries the raw signal `f` for `Delta L_1 = L_1 - f`."""

    def _wav(self):
        return DoE(n_channels=4, dt=0.01, mu_max=0.1)

    def test_bank_is_one_lane_wider_than_the_scale_count(self):
        w = self._wav()
        K = w.n_channels - 1
        g = w.to_nir()
        assert g.nodes["fanout"].weight.shape == (K + 1, 1)
        assert g.nodes["li_stage_0"].tau.shape == (K + 1,)

    def test_passthrough_tau_degenerates_in_float32(self):
        """alpha underflows and the input factor is exactly 1, so v[n] = x[n]."""
        from swavelet.nir_export import _passthrough_tau

        for dt in (1.0, 0.01, 1.0 / 360, 1e-5):
            tau = _passthrough_tau(dt)
            alpha = np.exp(-dt / tau)
            assert alpha < np.finfo(np.float32).tiny
            assert np.float32(1.0) - np.float32(alpha) == np.float32(1.0)

    def test_passthrough_tau_rejects_nonpositive_dt(self):
        from swavelet.nir_export import _passthrough_tau

        with pytest.raises(ValueError, match="dt must be positive"):
            _passthrough_tau(0.0)

    def test_connectivity_reproduces_reference_analysis(self):
        """W @ [L_1..L_K, f] must equal the wavelet's own `__call__` output.

        This is the test the old exporter failed: with row 0 = `L_1` instead of
        `L_1 - f`, the leading bandpass channel was wrong by exactly the signal.
        """
        import jax.numpy as jnp

        w = self._wav()
        K = w.n_channels - 1
        rng = np.random.RandomState(0)
        signal = jnp.array(rng.randn(200))

        scales = [
            np.asarray(w.limit_kernel_response(w.params, signal, k)) for k in range(K)
        ]
        bank = np.vstack(scales + [np.asarray(signal)])  # last lane = passthrough

        W = w.to_nir().nodes["connectivity"].weight
        got = W @ bank
        want = np.asarray(w(w.params, signal))

        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)


# --- End-to-end: the exported graph reproduces the reference encoder ---

def _simulate_chain(g, signal, dt):
    """Run the exported chain `fanout -> LI stages -> connectivity -> LIF`.

    Plain NIR semantics, no swavelet internals: LI/LIF integrate as
    `v = alpha*v + r*(1-alpha)*x` with `alpha = exp(-dt/tau)`, and a LIF spikes
    when `v >= v_threshold`, resetting to `v_reset`. Returns (neurons, T) spikes.
    """
    li_names = sorted(n for n in g.nodes if n.startswith("li_stage_"))
    fan = g.nodes["fanout"]
    conn = g.nodes["connectivity"]
    lif = g.nodes["lif"]

    li_state = [np.zeros(g.nodes[n].tau.shape[0]) for n in li_names]
    v_mem = np.zeros(lif.tau.shape[0])
    lif_alpha = np.exp(-dt / np.asarray(lif.tau, dtype=float))

    out = []
    for x in np.asarray(signal, dtype=float):
        lane = fan.weight @ np.array([x]) + fan.bias
        for s, name in enumerate(li_names):
            node = g.nodes[name]
            a = np.exp(-dt / np.asarray(node.tau, dtype=float))
            li_state[s] = a * li_state[s] + np.asarray(node.r, dtype=float) * (1 - a) * lane
            lane = li_state[s]

        current = conn.weight @ lane + conn.bias
        v_mem = lif_alpha * v_mem + np.asarray(lif.r, dtype=float) * (1 - lif_alpha) * current
        spikes = (v_mem >= np.asarray(lif.v_threshold, dtype=float)).astype(float)
        v_mem = np.where(spikes > 0, np.asarray(lif.v_reset, dtype=float), v_mem)
        out.append(spikes)
    return np.array(out).T


def _reference_spikes(wavelet, signal):
    """Reference spike trains as a hard {0,1} array.

    The reference emits a straight-through estimate
    (`spikes + smooth - stop_gradient(smooth)`), so in float32 a spike reads as
    0.99999994 rather than exactly 1.0. Spike *times* are what the encoding is;
    binarize so the comparison is about those and not about STE rounding.
    """
    import jax.numpy as jnp

    return (np.asarray(wavelet(wavelet.params, jnp.array(signal))) > 0.5).astype(float)


class TestExportRoundTrip:
    """The serialized graph, simulated as plain NIR, must equal the reference `__call__`."""

    def _wav(self):
        return SpikingDoE(n_channels=5, dt=1 / 360.0, mu_max=0.2, c=2.0, threshold=0.1)

    def _signal(self, n=400):
        rng = np.random.RandomState(0)
        sig = np.cumsum(rng.randn(n))  # drifting, so every scale sees structure
        return (sig - sig.mean()) / (sig.std() + 1e-8)

    def test_simulated_export_matches_reference_spikes(self):
        import jax.numpy as jnp

        w = self._wav()
        signal = self._signal()
        got = _simulate_chain(w.to_nir(), signal, w.dt)
        want = _reference_spikes(w, signal)

        assert got.shape == want.shape
        assert want.sum() > 0, "reference produced no spikes; test is vacuous"
        np.testing.assert_array_equal(got, want)

    def test_roundtrip_through_disk_preserves_behaviour(self, tmp_path):
        """nir.write/nir.read must not perturb the exported encoder."""
        import jax.numpy as jnp

        w = self._wav()
        signal = self._signal()
        path = tmp_path / "encoder.nir"
        nir.write(str(path), w.to_nir())
        reloaded = nir.read(str(path))

        got = _simulate_chain(reloaded, signal, w.dt)
        want = _reference_spikes(w, signal)
        np.testing.assert_array_equal(got, want)

    def test_negative_lobes_actually_fire(self):
        """Guards the polarity bank: odd (negative) neurons must be active."""
        import jax.numpy as jnp

        w = self._wav()
        signal = self._signal()
        spikes = _reference_spikes(w, signal)
        assert spikes[1::2].sum() > 0, "negative bank silent; polarity pairs broken"
