"""Fig. 75 - Ashby material-property chart: Young's modulus vs density.

The materials-selection classic: material families as ellipses on
log-log axes (drawn parametrically in log space, so they stay elliptical
on the chart), spanning approximate, generic property ranges, with the
minimum-mass design guidelines E/rho, E^(1/2)/rho and E^(1/3)/rho as
dashed lines of slope 1, 2 and 3. Label rotations are computed from the
axes' decade aspect so the guideline labels lie along their lines.
"""

import numpy as np
import matplotlib.pyplot as plt

import ashby
import journal_style as js

js.apply()
HERE = js.HERE

# family: (name, log10 rho center, log10 E center, thickness dec, length dec,
#          tilt deg of the long axis in log space, colour, label dx, dy)
FAMILIES = [
    ("Foams", -1.05, -2.10, 1.05, 3.10, 62, "C0", 0.0, 0.0),
    ("Elastomers", 0.02, -2.00, 0.26, 1.80, 75, "C1", 0.30, 0.0),
    ("Polymers", 0.06, 0.25, 0.26, 0.85, 60, "C2", 0.42, -0.1),
    ("Woods", -0.27, 0.95, 0.33, 0.75, 55, "C3", -0.52, 0.0),
    ("Composites", 0.23, 1.75, 0.20, 0.80, 55, "C4", -0.72, 0.1),
    ("Metals", 0.72, 2.02, 0.72, 0.90, 40, "C5", 0.30, -0.55),
    ("Ceramics", 0.55, 2.62, 0.30, 0.55, 45, "#F0E442", -0.25, 0.42),
]

# ------------------------------------------------------------- PLOT ----
fig, ax = plt.subplots(figsize=(4.6, 3.7))
ashby.setup(ax, (0.01, 30), (1e-4, 2e3),
            r"density, $\rho$ (Mg m$^{-3}$)",
            r"Young's modulus, $E$ (GPa)",
            xticks=[0.01, 0.1, 1, 10])

# guide lines of slope n through (rho, E) = (10, 1e-3)
rho = np.logspace(-2, np.log10(30), 100)
angles = []
for n in (1, 2, 3):
    e_line = 1e-3 * (rho / 10.0) ** n
    # Self-check: merit index E^(1/n) / rho is constant along the guideline
    merit = e_line ** (1.0 / n) / rho
    assert np.allclose(merit, merit[0], rtol=1e-12)
    ax.plot(rho, e_line, ls="--", lw=0.8, color="0.45", zorder=1)
    ang = ashby.slope_angle(ax, n)
    angles.append(ang)
    sup = "" if n == 1 else rf"^{{1/{n}}}"
    rho_lab = {1: 1.9, 2: 4.3, 3: 20.5}[n]
    e_lab = {1: 2.7e-4, 2: 2.5e-4, 3: 1.35e-2}[n]
    ax.text(rho_lab, e_lab, rf"$E{sup}/\rho$", rotation=ang, fontsize=6.5,
            color="0.35", rotation_mode="anchor", ha="center")
assert 0.0 < angles[0] < angles[1] < angles[2] < 90.0
ax.text(0.68, 1.8e-4, "minimum-mass\ndesign guides", fontsize=6,
        color="0.45", ha="right", va="bottom")

for name, cx, cy, w, h, ang, color, dx, dy in FAMILIES:
    ashby.bubble(ax, cx, cy, w, h, ang, color, name, dx, dy)

for ext in ("png", "pdf"):
    fig.savefig(HERE / f"fig075_ashby.{ext}")
plt.close(fig)
print("saved fig075_ashby.png / .pdf")
