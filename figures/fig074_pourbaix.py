"""Fig. 74 - Pourbaix (E-pH) diagram for iron, computed line by line.

A simplified corrosion map of the Fe-H2O system at 25 C with dissolved
species at 1e-6 M. Every boundary is a Nernst line E = E0 - 0.0592
(nH/ne) pH (shifted for the ion activity); the water-stability window
is the dashed pair (a) H+/H2 and (b) O2/H2O. A quiet self-check is
built in: three independently written boundaries (Fe2+/Fe2O3,
Fe2+/Fe3O4, Fe3O4/Fe2O3) meet at one triple point (pH 7.28), as they
must. Regions: immunity (Fe), corrosion (Fe2+, Fe3+), passivation
(Fe2O3, Fe3O4). Approximate textbook thermodynamic values.
"""

import numpy as np
import matplotlib.pyplot as plt

import journal_style as js

js.apply()
HERE = js.HERE

TOP, BOT = 1.75, -1.25

# -------- self-consistent thermodynamic parameters (298.15 K, 1e-6 M) ----
F_CONST = 96485.3321                               # C mol^-1
R_GAS, TEMP = 8.3144626, 298.15
SLOPE = R_GAS * TEMP * np.log(10.0) / F_CONST      # 0.059159 V per pH unit
LOG_C = -6.0                                       # log10([Fe species] / M)

# Standard molar Gibbs energies of formation Delta_Gf^0 (J mol^-1)
G_H2O = -237140.0
G_FE = 0.0
G_FE2 = -84907.0                                   # E^0(Fe2+/Fe) = -0.440 V
G_FE3 = -10517.0                                   # E^0(Fe3+/Fe2+) = +0.771 V
G_FE2O3 = -742200.0                                # hematite
G_FE3O4 = -1015400.0                               # magnetite

E_FE_FE2 = (G_FE2 - G_FE) / (2.0 * F_CONST) + 0.5 * SLOPE * LOG_C
E_FE2_FE3 = (G_FE3 - G_FE2) / F_CONST
PH_FE3_OX = (G_FE2O3 - 2.0 * G_FE3 - 3.0 * G_H2O
             - 2.0 * F_CONST * SLOPE * LOG_C) / (6.0 * F_CONST * SLOPE)

E0_FE2_FE2O3 = ((G_FE2O3 - 2.0 * G_FE2 - 3.0 * G_H2O) / (2.0 * F_CONST)
                - SLOPE * LOG_C)
E0_FE3O4_FE2O3 = (3.0 * G_FE2O3 - 2.0 * G_FE3O4 - G_H2O) / (2.0 * F_CONST)
E0_FE2_FE3O4 = ((G_FE3O4 - 3.0 * G_FE2 - 4.0 * G_H2O) / (2.0 * F_CONST)
                - 1.5 * SLOPE * LOG_C)
E0_FE_FE3O4 = (G_FE3O4 - 3.0 * G_FE - 4.0 * G_H2O) / (8.0 * F_CONST)
E0_O2_H2O = -G_H2O / (2.0 * F_CONST)


def e_fe2_fe2o3(ph):                               # Fe2O3 + 6H+ + 2e = 2Fe2+ + 3H2O
    return E0_FE2_FE2O3 - 3.0 * SLOPE * ph


def e_fe3o4_fe2o3(ph):                             # 3Fe2O3 + 2H+ + 2e = 2Fe3O4 + H2O
    return E0_FE3O4_FE2O3 - SLOPE * ph


def e_fe2_fe3o4(ph):                               # Fe3O4 + 8H+ + 2e = 3Fe2+ + 4H2O
    return E0_FE2_FE3O4 - 4.0 * SLOPE * ph


def e_fe_fe3o4(ph):                                # Fe3O4 + 8H+ + 8e = 3Fe + 4H2O
    return E0_FE_FE3O4 - SLOPE * ph


# Triple points & exact Hess-law closure self-checks (< 1e-12 V)
PH_T = (E0_FE2_FE2O3 - E0_FE3O4_FE2O3) / (2.0 * SLOPE)
E_T = e_fe2_fe2o3(PH_T)
PH_9 = (E0_FE2_FE3O4 - E_FE_FE2) / (4.0 * SLOPE)

assert abs(e_fe2_fe2o3(PH_FE3_OX) - E_FE2_FE3) < 1e-12
assert abs(e_fe3o4_fe2o3(PH_T) - E_T) < 1e-12
assert abs(e_fe2_fe3o4(PH_T) - E_T) < 1e-12
assert abs(e_fe2_fe3o4(PH_9) - E_FE_FE2) < 1e-12
assert abs(e_fe_fe3o4(PH_9) - E_FE_FE2) < 1e-12

# ------------------------------------------------------------- PLOT ----
fig, ax = plt.subplots(figsize=(4.3, 3.5))

regions = [  # polygon, facecolor, alpha
    ([(0, BOT), (14, BOT), (14, e_fe_fe3o4(14)), (PH_9, E_FE_FE2),
      (0, E_FE_FE2)], "0.90", 1.0),
    ([(0, E_FE_FE2), (PH_9, E_FE_FE2), (PH_T, E_T),
      (PH_FE3_OX, E_FE2_FE3), (0, E_FE2_FE3)], "C1", 0.20),
    ([(0, E_FE2_FE3), (PH_FE3_OX, E_FE2_FE3), (PH_FE3_OX, TOP),
      (0, TOP)], "C1", 0.34),
    ([(PH_FE3_OX, TOP), (PH_FE3_OX, E_FE2_FE3), (PH_T, E_T),
      (14, e_fe3o4_fe2o3(14)), (14, TOP)], "C2", 0.18),
    ([(PH_T, E_T), (PH_9, E_FE_FE2), (14, e_fe_fe3o4(14)),
      (14, e_fe3o4_fe2o3(14))], "C2", 0.32),
]
for poly, fc, alpha in regions:
    ax.fill(*zip(*poly), facecolor=fc, alpha=alpha, lw=0, zorder=0)

# solid boundaries
ax.plot([0, PH_9], [E_FE_FE2, E_FE_FE2], color="black", lw=1.0)
ax.plot([0, PH_FE3_OX], [E_FE2_FE3, E_FE2_FE3], color="black", lw=1.0)
ax.plot([PH_FE3_OX, PH_FE3_OX], [E_FE2_FE3, TOP], color="black", lw=1.0)
ph = np.linspace(PH_FE3_OX, PH_T, 20)
ax.plot(ph, e_fe2_fe2o3(ph), color="black", lw=1.0)
ph = np.linspace(PH_T, 14, 20)
ax.plot(ph, e_fe3o4_fe2o3(ph), color="black", lw=1.0)
ph = np.linspace(PH_T, PH_9, 20)
ax.plot(ph, e_fe2_fe3o4(ph), color="black", lw=1.0)
ph = np.linspace(PH_9, 14, 20)
ax.plot(ph, e_fe_fe3o4(ph), color="black", lw=1.0)

# water stability window (dashed)
ph = np.linspace(0, 14, 20)
ax.plot(ph, -SLOPE * ph, ls="--", lw=0.9, color="0.35")
ax.plot(ph, E0_O2_H2O - SLOPE * ph, ls="--", lw=0.9, color="0.35")
ax.text(5.0, -SLOPE * 5.0 + 0.05, "(a) H$^+$/H$_2$", fontsize=6.5,
        color="0.35", rotation=-12)
ax.text(2.6, E0_O2_H2O - SLOPE * 2.6 + 0.05, "(b) O$_2$/H$_2$O", fontsize=6.5,
        color="0.35", rotation=-12)

labels = [(6.8, -0.95, "immunity\n(Fe)", "0.25"),
          (3.1, 0.02, "corrosion\n(Fe$^{2+}$)", "C1"),
          (0.85, 1.32, "Fe$^{3+}$", "C1"),
          (9.6, 0.24, "passivation\n(Fe$_2$O$_3$)", "C2"),
          (11.6, -0.60, "Fe$_3$O$_4$", "C2")]
for x, y, txt, c in labels:
    ax.text(x, y, txt, ha="center", fontsize=7.5, color=c)
ax.text(13.7, -1.17, "[Fe species] = 10$^{-6}$ M, 25 \u00b0C", fontsize=6,
        ha="right", color="0.35")

ax.set_xlim(0, 14)
ax.set_ylim(BOT, TOP)
ax.set_xlabel("pH")
ax.set_ylabel("potential, $E$ vs. SHE (V)")

for ext in ("png", "pdf"):
    fig.savefig(HERE / f"fig074_pourbaix.{ext}")
plt.close(fig)
print("saved fig074_pourbaix.png / .pdf")
