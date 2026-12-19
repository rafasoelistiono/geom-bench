"""Metric B -- SMOOTHNESS via SPARC (spectral arc length).

SPARC is the arc length of the frequency-normalised Fourier magnitude spectrum of the speed
profile. Chosen over LDLJ on published evidence: across a systematic comparison of smoothness
measures, only SPARC and LDLJ were reliable, and SPARC stayed "relatively immune" to noise at
SNR 10 where LDLJ distorted severely at SNR 100 -- the authors' explicit recommendation is
SPARC over LDLJ (Balasubramanian, Melendez-Calderon, Roby-Brami & Burdet, J. NeuroEngineering
and Rehabilitation 12:112, 2015). Algorithm and default parameters follow the authors'
reference implementation at github.com/siva82kb/SPARC (scripts/smoothness.py).

SIGN CONVENTION -- easy to get backwards. SPARC values are NEGATIVE, and closer to zero is
smoother. So the WORST segment is the MINIMUM (most negative) value, and `worst` below is
`min`, not `max`.

A GEOMETRIC PATH HAS NO SPEED PROFILE. SPARC is undefined on raw waypoints, so the path must
be time-parameterized first. Computing it on un-parameterized, un-simplified RRT-Connect
output measures the sampler's random tree rather than the plan -- the single most likely way
to produce a number that looks rigorous and means nothing. The backend actually used is
recorded in the output as `timeparam_backend`, because a fallback changes what the metric
measures and that must never be silent.

PER SEGMENT, NEVER PER EPISODE. SPARC assumes one discrete movement with a start and an end.
One planned action is one such movement; a whole episode is not, and a whole-episode value
would mostly encode how many actions the plan had.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from . import config
from .artifacts import ActionArtifact


# --------------------------------------------------------------------------- #
# SPARC itself  (port of siva82kb/SPARC -- keep this attribution)
# --------------------------------------------------------------------------- #
def sparc(speed: np.ndarray, fs: float,
          pad_level: int = config.SPARC_PAD_LEVEL,
          fc_max: float = config.SPARC_FC_MAX,
          amp_th: float = config.SPARC_AMP_THRESHOLD) -> Optional[float]:
    """Spectral arc length of a speed profile sampled at `fs` Hz. Negative; 0 is smoothest."""
    v = np.asarray(speed, float)
    v = v[np.isfinite(v)]
    if v.size < 4 or not np.any(v > 0):
        return None

    nfft = int(2 ** (np.ceil(np.log2(v.size)) + pad_level))
    mag = np.abs(np.fft.fft(v, nfft))
    if mag[0] <= 0:
        return None
    mag = mag / mag[0]                       # normalise by the DC term

    freq = np.arange(nfft) * fs / nfft
    # cutoff: the last frequency at or below fc_max whose normalised magnitude still exceeds
    # the amplitude threshold
    inband = np.where(freq <= fc_max)[0]
    if inband.size < 2:
        return None
    above = inband[mag[inband] >= amp_th]
    fc_idx = int(above[-1]) if above.size else int(inband[-1])
    if fc_idx < 1:
        return None

    f = freq[: fc_idx + 1]
    m = mag[: fc_idx + 1]
    df = f[1] - f[0]
    if df <= 0:
        return None
    # arc length of the normalised spectrum
    dm = np.diff(m)
    seg = np.sqrt((df / f[-1]) ** 2 + dm ** 2)
    return float(-np.sum(seg))


# --------------------------------------------------------------------------- #
# time parameterization
# --------------------------------------------------------------------------- #
def time_parameterize(waypoints: np.ndarray, vlim: np.ndarray, alim: np.ndarray,
                      dt: float = config.TRAJ_SAMPLE_DT) -> tuple[np.ndarray, str]:
    """Waypoints -> joint positions sampled at `dt`. Returns (samples, backend_name).

    TOPP-RA is preferred: it is time-optimal subject to the arm's real velocity and
    acceleration limits, so the speed profile reflects the path rather than an arbitrary
    timing choice. The trapezoidal fallback exists so the metric degrades to something
    stated rather than failing outright, and it IS a different measurement -- the backend
    name travels with the result for exactly that reason.
    """
    wp = np.asarray(waypoints, float)
    if wp.ndim != 2 or len(wp) < 2:
        return np.empty((0, wp.shape[1] if wp.ndim == 2 else 0)), "none"

    try:
        import toppra
        import toppra.algorithm
        import toppra.constraint

        ss = np.linspace(0.0, 1.0, len(wp))
        path = toppra.SplineInterpolator(ss, wp)
        pc = toppra.constraint.JointVelocityConstraint(
            np.column_stack([-vlim, vlim]))
        ac = toppra.constraint.JointAccelerationConstraint(
            np.column_stack([-alim, alim]))
        jnt = toppra.algorithm.TOPPRA([pc, ac], path).compute_trajectory()
        if jnt is None:
            raise RuntimeError("TOPPRA returned no trajectory")
        ts = np.arange(0.0, jnt.duration, dt)
        return np.asarray(jnt(ts), float), "toppra"
    except Exception:
        return _trapezoidal(wp, vlim, alim, dt), "trapezoidal_fallback"


def _trapezoidal(wp: np.ndarray, vlim: np.ndarray, alim: np.ndarray,
                 dt: float) -> np.ndarray:
    """Constant-speed traversal of the polyline at the most limiting joint rate.

    Deliberately simple. It is a fallback, not a rival to TOPP-RA, and pretending otherwise
    would hide which one produced a number.
    """
    seg = np.linalg.norm(np.diff(wp, axis=0), axis=1)
    total = float(seg.sum())
    if total <= 0:
        return wp[:1]
    v = float(np.min(vlim)) if np.ndim(vlim) else float(vlim)
    duration = max(total / max(v, 1e-6), dt * 2)
    ts = np.arange(0.0, duration, dt)
    s = np.clip(ts / duration, 0.0, 1.0) * total
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    out = np.empty((len(s), wp.shape[1]))
    for j in range(wp.shape[1]):
        out[:, j] = np.interp(s, cum, wp[:, j])
    return out


# --------------------------------------------------------------------------- #
def action_speed_profile(a: ActionArtifact, fk: Callable, vlim, alim,
                         dt: float = config.TRAJ_SAMPLE_DT) -> dict | None:
    """The time-parameterised TCP speed profile of one action, and its SPARC.

    Returns `{t, speed, pts, sparc, backend}`, or None if the action is too short to
    parameterise.

    THIS EXISTS SO A FIGURE CANNOT DISAGREE WITH THE METRIC. SPARC is a property of the
    speed profile, not of the path's shape -- two geometrically identical paths can score
    very differently. So any plot of "what smoothness measures" must show *this* signal, and
    the only way to guarantee that is for the plot and the score to come from one function.
    `action_sparc` is a thin wrapper over it.
    """
    wp = np.asarray(a.waypoints, float)
    if wp.ndim != 2 or len(wp) < 2:
        return None

    samples, backend = time_parameterize(wp, np.asarray(vlim, float),
                                         np.asarray(alim, float), dt)
    if len(samples) < 4:
        return None

    pts = np.asarray([fk(q) for q in samples], float)
    speed = np.linalg.norm(np.diff(pts, axis=0), axis=1) / dt
    return {"t": np.arange(len(speed)) * dt, "speed": speed, "pts": pts,
            "sparc": sparc(speed, fs=1.0 / dt), "backend": backend,
            "n_samples": len(samples)}


def action_sparc(a: ActionArtifact, fk: Callable, vlim, alim,
                 dt: float = config.TRAJ_SAMPLE_DT) -> dict:
    """SPARC of one planned motion, from the Cartesian TCP speed profile.

    `fk(q) -> (x, y, z)` keeps MuJoCo out of this module.
    """
    prof = action_speed_profile(a, fk, vlim, alim, dt)
    if prof is None:
        wp = np.asarray(a.waypoints, float)
        short = wp.ndim == 2 and len(wp) >= 2
        return {"sparc": None, "backend": "short" if short else "none", "n_samples": 0}
    return {"sparc": prof["sparc"], "backend": prof["backend"],
            "n_samples": prof["n_samples"]}


def episode_sparc(actions, fk: Callable, vlim, alim) -> dict:
    per = [action_sparc(a, fk, vlim, alim) for a in actions]
    vals = [p["sparc"] for p in per if p["sparc"] is not None]
    backends = {p["backend"] for p in per}
    return {
        "mean": float(np.mean(vals)) if vals else None,
        # WORST = MINIMUM. SPARC is negative and closer to zero is smoother.
        "worst": float(np.min(vals)) if vals else None,
        "per_segment": [p["sparc"] for p in per],
        "timeparam_backend": "|".join(sorted(backends)),
    }
