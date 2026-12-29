"""Fig. 54 - Cyclic voltammetry at several scan rates (single column).

The electrochemist's duck: forward/reverse sweeps forming closed loops,
scan rates encoded by a sequential colormap, a scan-direction arrow, and
the diagnostic inset - anodic peak current vs sqrt(scan rate), whose
linearity (Randles-Sevcik) indicates diffusion control.
"""

from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import stats

HERE = Path(__file__).resolve().parent
plt.style.use(str(HERE / "publication.mplstyle"))

rng = np.random.default_rng(54)

# --------- reversible Nernstian planar-diffusion CV parameters --------
F_CONST, R_GAS, TEMP = 96485.3321, 8.3144626, 298.15
N_EL = 1
E0 = 0.22                                      # formal potential (V)
E_START, E_SWITCH = -0.20, 0.60                # sweep limits (V)
A_CM2 = 0.0707                                 # 3 mm glassy-carbon disk (cm^2)
C_BULK = 2.50e-6                               # 2.50 mM in mol cm^-3
D_CM2S = 7.2e-6                                # diffusivity (cm^2 s^-1)
CDL_UF = 3.5                                   # double-layer capacitance (uF)
TAU_RC = 0.004                                 # cell charging time constant (s)


def simulate_cv(v_mvs, n_half=900, n_cycles=2):
    """Exact semi-integral convolution of Nernst surface concentration.

    Runs n_cycles triangular sweeps and returns the final periodic cycle
    (potential in V, total current in uA, and pure Faradaic current in uA).
    """
    v = v_mvs * 1e-3                           # V s^-1
    t_half = (E_SWITCH - E_START) / v
    dt = t_half / n_half
    e_up = np.linspace(E_START, E_SWITCH, n_half, endpoint=False)
    e_dn = np.linspace(E_SWITCH, E_START, n_half, endpoint=False)
    e_one = np.concatenate([e_up, e_dn])
    e_all = np.concatenate([np.tile(e_one, n_cycles), [E_START]])

    # Surface oxidized fraction f(t) = C_O(0,t)/C* from Nernst equation
    f = 1.0 / (1.0 + np.exp(-N_EL * F_CONST * (e_all - E0) / (R_GAS * TEMP)))
    df = np.diff(f)                            # length M = 2*n_half*n_cycles
    m_tot = df.size
    k = np.arange(1, m_tot + 1, dtype=float)
    weights = 2.0 * (np.sqrt(k) - np.sqrt(k - 1.0)) / np.sqrt(dt)
    # Exact product-integration of int_0^t f'(tau)/sqrt(t - tau) dtau
    conv = np.convolve(df, weights)[:m_tot]
    pref_ua = 1e6 * N_EL * F_CONST * A_CM2 * C_BULK * np.sqrt(D_CM2S / np.pi)
    i_far = np.concatenate([[0.0], pref_ua * conv])

    # Double-layer charging current with finite RC relaxation at vertices
    t_all = np.arange(e_all.size) * dt
    de_dt = np.where((np.arange(e_all.size) // n_half) % 2 == 0, v, -v)
    i_cap = np.zeros_like(e_all)
    alpha = np.exp(-dt / TAU_RC)
    for idx in range(1, e_all.size):
        target = CDL_UF * de_dt[idx - 1]       # uF * (V/s) = uA
        i_cap[idx] = alpha * i_cap[idx - 1] + (1.0 - alpha) * target

    sl = slice(2 * n_half * (n_cycles - 1), 2 * n_half * n_cycles + 1)
    ip_far_c1 = float(np.max(i_far[:n_half + 1]))
    return e_all[sl], i_far[sl] + i_cap[sl], i_far[sl], n_half, ip_far_c1


# ------------------------------------------------------------- DATA ----
rates = [10, 25, 50, 100, 200]                 # mV s^-1
cmap = mpl.colormaps["viridis"]

# ------------------------------------------------------------- PLOT ----
fig, ax = plt.subplots(figsize=(3.5, 3.0))
ip_a_corr = []
ip_c1_list = []
dep_list = []

for i, v in enumerate(rates):
    e_cyc, i_tot, i_far, n_half, ip_c1 = simulate_cv(v)
    ip_c1_list.append(ip_c1)
    i_noisy = i_tot + rng.normal(0.0, 0.12, e_cyc.size)
    color = cmap(0.15 + 0.7 * i / (len(rates) - 1))
    ax.plot(e_cyc, i_noisy, color=color, lw=1.0, label=f"{v}")

    # Baseline subtraction from pre-peak forward region
    e_fwd, i_fwd = e_cyc[:n_half + 1], i_tot[:n_half + 1]
    e_rev, i_rev = e_cyc[n_half:], i_tot[n_half:]
    base_mask = (e_fwd >= -0.08) & (e_fwd <= 0.02)
    i_base = float(np.mean(i_fwd[base_mask]))
    ip_a_corr.append(float(np.max(i_fwd) - i_base))

    epa = float(e_fwd[np.argmax(i_far[:n_half + 1])])
    epc = float(e_rev[np.argmin(i_far[n_half:])])
    dep_list.append((epa - epc) * 1e3)

# Self-checks: reversible Nernstian dEp (~57-60 mV) & Randles-Sevcik linearity
assert all(55.0 <= dep <= 63.0 for dep in dep_list), f"dEp out of range: {dep_list}"
sqv = np.sqrt(np.asarray(rates, dtype=float))
res = stats.linregress(sqv, ip_a_corr)
assert res.rvalue**2 > 0.9999

# First-sweep Faradaic peak matches Nicholson-Shain 0.4463 prefactor to < 0.5%
rs_slope_theory = (
    1e6 * 0.4463 * N_EL * F_CONST * A_CM2 * C_BULK
    * np.sqrt(N_EL * F_CONST * D_CM2S * 1e-3 / (R_GAS * TEMP))
)
assert np.allclose(np.asarray(ip_c1_list) / sqv, rs_slope_theory, rtol=5e-3)

ax.annotate("", xy=(0.14, 23.0), xytext=(-0.02, 15.0),
            arrowprops=dict(arrowstyle="-|>", lw=0.9, color="0.35"))
ax.set_xlim(-0.23, 0.63)
ax.set_ylim(-76, 78)
ax.set_xlabel("Potential vs. Ag/AgCl (V)")
ax.set_ylabel("Current (\u00b5A)")
ax.legend(title="$v$ (mV s$^{-1}$)", fontsize=6, title_fontsize=6.5,
          loc="upper left")

# inset: baseline-corrected Randles-Sevcik linearity
axins = ax.inset_axes([0.61, 0.11, 0.36, 0.29])
axins.plot(sqv, res.intercept + res.slope * sqv, color="C1", lw=0.9)
axins.plot(sqv, ip_a_corr, "o", ms=3, color="C0")
axins.set_xlabel(r"$v^{1/2}$ ($\mathrm{mV^{1/2}\ s^{-1/2}}$)",
                 fontsize=5.5, labelpad=1)
axins.set_ylabel(r"$i_{p,a}$ (µA)", fontsize=5.8, labelpad=1)
axins.tick_params(labelsize=5.5)
axins.text(0.06, 0.94, f"$R^2$ = {res.rvalue**2:.4f}",
           transform=axins.transAxes, fontsize=5.3, va="top")

for ext in ("png", "pdf"):
    fig.savefig(HERE / f"fig054_cyclic_voltammetry.{ext}")
plt.close(fig)
print("saved fig054_cyclic_voltammetry.png / .pdf")
