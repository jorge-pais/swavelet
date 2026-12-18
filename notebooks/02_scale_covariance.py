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
# # 02 — Scale covariance
#
# The central claim of the `swavelet` paper: these wavelets are **scale
# covariant** — when a signal is stretched or compressed in time, its wavelet
# representation transforms *predictably* instead of changing shape arbitrarily.
#
# This notebook makes that visible with a single event played at two speeds:
#
# 1. Encode a short burst and a 2× time-stretched copy with the **same**
#    wavelet. The slower event's response moves exactly `log_c(2) = 1` channel
#    coarser, with the same shape.
# 2. Encode the slow event with a wavelet whose scales are all 2× coarser.
#    Now the two representations line up channel-for-channel — the definition
#    of scale covariance.

# %%
import jax.numpy as jnp
import matplotlib.pyplot as plt

from swavelet import DoE

# %% [markdown]
# ## One event, two speeds
#
# A Gaussian-windowed sinusoid burst — a stand-in for any transient event
# (a drum hit, an ECG QRS complex, a keystroke). `slow(t) = fast(t / 2)`:
# twice as long, half the frequency, same shape.

# %%
dt = 1e-3
t = jnp.arange(0, 2.0, dt)


def burst(t, t0, width, freq):
    """Gaussian-windowed sinusoid centred at t0."""
    env = jnp.exp(-0.5 * ((t - t0) / width) ** 2)
    return env * jnp.sin(2 * jnp.pi * freq * (t - t0))


fast = burst(t, t0=0.5, width=0.02, freq=25.0)
slow = jnp.interp(t / 2.0, t, fast)  # slow(t) = fast(t/2)

S = 2.0  # time-stretch factor

fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(t, fast, label="fast event")
ax.plot(t, slow, label=f"slow event ({S:g}× stretched)")
ax.legend()
ax.set_xlabel("time (s)")
ax.set_title("Same event at two speeds")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Same wavelet, both speeds
#
# We encode both signals with one DoE wavelet (`c=2`, so adjacent channels
# differ by a factor 2 in time constant). Scale covariance predicts the slow
# event's coefficient pattern is the fast event's pattern **shifted one
# channel coarser and stretched 2× in time**.

# %%
C = 2.0
w = DoE(n_channels=7, dt=dt, mu_max=0.08, c=C)
mus = w.time_scales()
print("Smoothing time constants (s):", [float(f"{mu:.4f}") for mu in mus])

coeffs_fast = w(w.params, fast)
coeffs_slow = w(w.params, slow)

row_labels = [f"ΔL μ={float(mu):.3f}s" for mu in mus] + [f"lowpass μ={float(mus[-1]):.3f}s"]

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for ax, coeffs, title in zip(
    axes, [coeffs_fast, coeffs_slow], ["fast event", f"slow event ({S:g}× stretched)"]
):
    vmax = float(jnp.max(jnp.abs(coeffs)))
    ax.imshow(coeffs, aspect="auto", cmap="RdBu_r", extent=[0, 2, -0.5, w.n_channels - 0.5],
              vmin=-vmax, vmax=vmax)
    ax.set_yticks(range(w.n_channels), row_labels)
    ax.set_title(title)
axes[1].set_xlabel("time (s)")
plt.tight_layout()
plt.show()

# %% [markdown]
# The burst lights up a band of channels in both cases — but for the slow
# event the band sits one row lower (coarser). To make the shift quantitative,
# compare per-channel energies:

# %%
def channel_energies(coeffs):
    """Normalized per-channel energy: which channels carry the event?"""
    e = jnp.sum(coeffs**2, axis=1)
    return e / jnp.sum(e)


e_fast = channel_energies(coeffs_fast)
e_slow = channel_energies(coeffs_slow)

x = jnp.arange(w.n_channels)
fig, ax = plt.subplots(figsize=(8, 3))
width = 0.4
ax.bar(x - width / 2, e_fast, width, label="fast event")
ax.bar(x + width / 2, e_slow, width, label=f"slow event ({S:g}× stretched)")
ax.set_xticks(x, [f"ch {i}" for i in range(w.n_channels)])
ax.set_ylabel("normalized energy")
ax.legend()
ax.set_title("Per-channel energy: the slow event's profile is shifted one channel coarser")
plt.tight_layout()
plt.show()

shift = float(jnp.log(S) / jnp.log(C))
print(f"Predicted channel shift: log_c({S:g}) = {shift:g} channel(s) coarser")

# %% [markdown]
# ## The covariance property, exactly
#
# Scale covariance says: smoothing the slow signal at scale `s·μ` gives the
# same result as smoothing the fast signal at scale `μ`, just read on a
# stretched time axis:
#
# $$L(t;\, s\mu)\,[f(\cdot/s)] \;=\; L(t/s;\; \mu)\,[f]$$
#
# So if we build a second wavelet `w_slow` whose time constants are all `s×`
# coarser (`mu_max * s`, same `c` and channel count) and encode the slow event
# with it, its per-channel energies should align with the fast event's energies
# **channel for channel** — no shift. (Energies pick up an overall factor `s`
# from the stretched time axis, which the normalization removes. Residual
# differences of a few percent come from the linear-interpolation time stretch
# and signal edges.)

# %%
w_slow = DoE(n_channels=7, dt=dt, mu_max=0.08 * S, c=C)
coeffs_slow_covariant = w_slow(w_slow.params, slow)
e_slow_covariant = channel_energies(coeffs_slow_covariant)

fig, ax = plt.subplots(figsize=(8, 3))
ax.bar(x - width / 2, e_fast, width, label="fast event, wavelet w")
ax.bar(x + width / 2, e_slow_covariant, width,
       label=f"slow event, wavelet w_slow (scales ×{S:g})")
ax.set_xticks(x, [f"ch {i}" for i in range(w.n_channels)])
ax.set_ylabel("normalized energy")
ax.legend()
ax.set_title("Scale-covariant pair: profiles now align channel-for-channel")
plt.tight_layout()
plt.show()

match = float(jnp.max(jnp.abs(e_fast - e_slow_covariant)))
print(f"max |energy profile difference| = {match:.2e}")

# %% [markdown]
# ## Why this matters
#
# Real-world events arrive at unpredictable rates — a speaker talks faster or
# slower, a heart beats quicker under stress. A scale-covariant encoder needs
# no retuning: the representation of an event at any speed is the same
# pattern, just read at a different channel offset. The spiking variants
# (notebook 03) inherit this property, which is what makes them practical as
# neuromorphic encoders.
#
# **Next:** [03 — Spiking encoding](03_spiking_encoding.py).
