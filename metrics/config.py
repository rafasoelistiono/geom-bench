"""Single source of every constant the motion-plan metrics depend on.

NO MAGIC NUMBERS ELSEWHERE. Results computed under different constants are not comparable,
so `config_hash()` covers all of them and the aggregator refuses to mix hashes. That is not
bureaucracy: interpolation resolution alone changes path length and clearance materially, so
two runs with different resolutions produce a plausible, wrong comparison.
"""
from __future__ import annotations

import hashlib
import json

# ---- shared pipeline -------------------------------------------------------- #
SIMPLIFY = True                 #: run OMPL PathSimplifier before measuring anything
INTERP_RESOLUTION = 0.01        #: rad; N = ceil(path.length() / INTERP_RESOLUTION)

# ---- SPARC ------------------------------------------------------------------ #
SPARC_AMP_THRESHOLD = 0.05      #: V~ amplitude threshold for the cutoff search
SPARC_FC_MAX = 10.0             #: Hz, upper bound on the spectral cutoff
SPARC_PAD_LEVEL = 4             #: nfft = 2^(ceil(log2(len(v))) + pad)
TRAJ_SAMPLE_DT = 0.005          #: s -- 200 Hz sampling of the time-parameterized trajectory

# ---- clearance -------------------------------------------------------------- #
CLEARANCE_DISTMAX = 0.15        #: m; mj_geomDistance caps here. Returns AT distmax mean
                                #: "nothing closer was found" -- right-censored, never
                                #: averaged as if exact.
CLEARANCE_LOW_THRESH = 0.02     #: m; "fraction of path below threshold"

# ---- seeds ------------------------------------------------------------------ #
N_SEEDS = 10                    #: planner seeds per motion query. Single-seed motion
                                #: numbers are not reportable -- RRT-Connect's run-to-run
                                #: cost variance is large enough to swamp model differences.


def as_dict() -> dict:
    return {k: v for k, v in globals().items()
            if k.isupper() and isinstance(v, (int, float, bool, str))}


def config_hash() -> str:
    """Stable hash over every constant above. Persisted with each artifact."""
    blob = json.dumps(as_dict(), sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:12]
