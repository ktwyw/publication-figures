"""Fig. 60 - Tauc plot with band-gap extrapolation (single column).

Optical band gaps from UV-vis absorption: (alpha*h*nu)^2 vs photon
energy for a direct allowed transition, a linear fit over the marked
Tauc region, dashed extrapolation to the abscissa, and the intercept
reported as E_g for each sample.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

HERE = Path(__file__).resolve().parent
plt.style.use(str(HERE / "publication.mplstyle"))

rng = np.random.default_rng(60)

# ------------------------------------------------------------- DATA ----
hv = np.linspace(2.4, 4.0, 260)                          # photon energy, eV


def tauc_signal(eg, slope, urbach=0.06, noise=0.012):
    """Direct-allowed (alpha*h*nu)^2 with C^1-joined Urbach tail below Eg + Eu.

    Above hv = Eg + Eu, y_clean = slope * (hv - Eg) is exact (unshifted);
    at hv = Eg + Eu, value (slope * Eu) and slope match the exponential tail.
    """
    e_join = eg + urbach
    y_clean = np.where(
        hv >= e_join,
        slope * (hv - eg),
        slope * urbach * np.exp((hv - e_join) / urbach),
    )
    return y_clean * (1.0 + rng.normal(0.0, noise, hv.size)), y_clean


samples = {"ZnO": (3.30, 1.20), "Co-doped ZnO": (2.92, 0.82)}

# ------------------------------------------------------------- PLOT ----
fig, ax = plt.subplots(figsize=(3.4, 2.8))

for i, (name, (eg_true, slope)) in enumerate(samples.items()):
    y, y_clean = tauc_signal(eg_true, slope)
    ax.plot(hv, y, color=f"C{i}", lw=1.1, label=name)

    fit_mask = (hv > eg_true + 0.10) & (hv < eg_true + 0.50)  # Tauc region
    # Exact noiseless intercept is identically eg_true; noisy fit within 0.02 eV
    res_clean = stats.linregress(hv[fit_mask], y_clean[fit_mask])
    assert abs(-res_clean.intercept / res_clean.slope - eg_true) < 1e-12
    res = stats.linregress(hv[fit_mask], y[fit_mask])
    eg_fit = -res.intercept / res.slope
    assert abs(eg_fit - eg_true) < 0.02

    xx = np.array([eg_fit, min(eg_true + 0.62, 3.98)])
    ax.plot(xx, res.intercept + res.slope * xx, ls="--", lw=0.8,
            color=f"C{i}")
    ax.plot(eg_fit, 0, marker="o", ms=4, mfc="white", mec=f"C{i}", mew=1.1,
            clip_on=False, zorder=4)
    place = [dict(xytext=(18, 12), ha="left"),
             dict(xytext=(-8, 28), ha="right")][i]
    ax.annotate(rf"$E_g$ = {eg_fit:.2f} eV", (eg_fit, 0),
                textcoords="offset points", fontsize=6.5, color=f"C{i}",
                **place)

ax.set_xlim(2.4, 4.0)
ax.set_ylim(0, 0.95)
ax.set_xlabel(r"Photon energy, $h\nu$ (eV)")
ax.set_ylabel(r"$(\alpha h\nu)^2$ (a.u.)")
ax.legend(loc="upper left", fontsize=6)

for ext in ("png", "pdf"):
    fig.savefig(HERE / f"fig060_tauc_bandgap.{ext}")
plt.close(fig)
print("saved fig060_tauc_bandgap.png / .pdf")
