"""Fig. 53 - Engineering stress-strain curves (single column).

Shows the full mechanical-test vocabulary: the 0.2% offset construction
for yield strength (dashed line parallel to the elastic slope), the UTS
marker, fracture crosses, and a zoom inset resolving the elastic region
where the offset construction actually happens.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
plt.style.use(str(HERE / "publication.mplstyle"))

rng = np.random.default_rng(53)


def stress_clean(e, E_gpa, sp, uts, e_uts, e_frac, n=0.22):
    """Noise-free engineering stress (MPa) vs engineering strain e (%)."""
    e_arr = np.asarray(e, dtype=float)
    E = E_gpa * 10.0                                # MPa per % strain
    ep = sp / E
    plastic = np.clip((e_arr - ep) / (e_uts - ep), 0.0, 1.0)
    s = np.where(e_arr <= ep, E * e_arr, sp + (uts - sp) * plastic**n)
    post = e_arr > e_uts
    s = np.where(post,
                 uts - (uts * 0.18) * (e_arr - e_uts) / (e_frac - e_uts), s)
    return s


def sample_curve(npts=900, **params):
    e = np.linspace(0.0, params["e_frac"], npts)
    s0 = stress_clean(e, **params)
    s = s0 * (1.0 + rng.normal(0.0, 0.0035, npts))
    s[0] = 0.0
    return e, s, s0


mats = {
    "Medium-C steel (annealed)": dict(E_gpa=200, sp=310, uts=480,
                                      e_uts=11.0, e_frac=15.5),
    "Alloy steel (cold-worked)": dict(E_gpa=205, sp=530, uts=640,
                                      e_uts=5.0, e_frac=7.5),
}
curves = {name: sample_curve(**p) for name, p in mats.items()}

# Exact 0.2% offset yield intersection with the constitutive curve
p_A = mats["Medium-C steel (annealed)"]
E_A = p_A["E_gpa"] * 10.0
ey_A = brentq(lambda x: float(stress_clean(x, **p_A)) - E_A * (x - 0.2),
              0.2, p_A["e_uts"])
sy_A = E_A * (ey_A - 0.2)
assert abs(float(stress_clean(ey_A, **p_A)) - sy_A) < 1e-6
assert 350.0 <= sy_A <= 400.0

# ------------------------------------------------------------- PLOT ----
fig, ax = plt.subplots(figsize=(3.5, 2.9))

for i, (name, (e, s, s0)) in enumerate(curves.items()):
    ax.plot(e, s, color=f"C{i}", label=name)
    ax.plot(e[-1], s[-1], "x", ms=6, mew=1.4, color=f"C{i}")     # fracture
    i_uts = int(np.argmax(s0))
    ax.plot(e[i_uts], s[i_uts], marker="v", ms=4, color=f"C{i}")

# 0.2% offset construction for Medium-C steel (annealed)
e_off = np.array([0.2, ey_A + 0.065])
ax.plot(e_off, (e_off - 0.2) * E_A, ls="--", lw=0.8, color="0.35")
ax.plot(ey_A, sy_A, "o", ms=4, mfc="white", mec="C0", mew=1.1, zorder=5)
ax.annotate(rf"$\sigma_y$ = {sy_A:.0f} MPa (0.2% offset)", (ey_A, sy_A),
            xytext=(12, -3), textcoords="offset points", fontsize=6)
ax.annotate("UTS", (p_A["e_uts"], p_A["uts"]), xytext=(4, 6),
            textcoords="offset points", fontsize=6)

ax.set_xlim(0, 16.5)
ax.set_ylim(0, 700)
ax.set_xlabel("Engineering strain (%)")
ax.set_ylabel("Engineering stress (MPa)")
ax.legend(loc="lower right", fontsize=5.8)

# inset: elastic region with the exact same stored curves and offset line
axins = ax.inset_axes([0.20, 0.08, 0.33, 0.38])
for i, (name, (e, s, _)) in enumerate(curves.items()):
    axins.plot(e, s, color=f"C{i}", lw=0.9)
axins.plot(e_off, (e_off - 0.2) * E_A, ls="--", lw=0.8, color="0.35")
axins.plot(ey_A, sy_A, "o", ms=3.5, mfc="white", mec="C0", mew=1.0, zorder=5)
axins.set_xlim(0, 0.72)
axins.set_ylim(0, 640)
axins.tick_params(labelsize=5.5)
ax.indicate_inset_zoom(axins, edgecolor="0.4", lw=0.7)

for ext in ("png", "pdf"):
    fig.savefig(HERE / f"fig053_stress_strain.{ext}")
plt.close(fig)
print("saved fig053_stress_strain.png / .pdf")
