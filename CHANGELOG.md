# Changelog

All notable changes to **Two Hundred Publication-Quality Figures** are documented in this file.

## [3.1.0] - 2026-12-29

### Added
- **100% Built-in Self-Checking Contract (`200 / 200` scripts):** Added governing-equation, statistical, and geometric `assert` self-checks across all 98 previously unchecked scripts (`fig001`--`fig099`), bringing built-in falsifiable self-checks to every script in the library.
- **Canvas-Bounds Verification (`manuscript.assert_in_canvas`):** Added `ms.assert_in_canvas(fig, tol_pt=0.5)` to `figures/manuscript.py` and wired it across all 100 exact-size manuscript figures (`fig101`--`fig200`), ensuring zero page-edge text clippings under both `Arial` and `DejaVu Sans`.
- **Failure Pattern 17 in `figure_guide.pdf`:** Documented cross-platform `Arial`/`Helvetica` missing Unicode sub/superscript and symbol glyphs (`U+2070`--`U+209F`, `U+2609`, `U+27E8`--`U+27E9`) and `MathTextParser` dummy-symbol substitution in `figures/build_guide.py`.
- **Interactive Web Gallery & Online Craft Guide:** Added `tools/build_site.py` and `.github/workflows/pages.yml` deploying a searchable, section- and domain-filterable interactive showcase of all 200 figures with high-resolution previews, vector PDF downloads, and one-click Python source copying at `https://ktwyw.github.io/publication-figures/`.
- **Cross-Platform Verification & Packaging:** Added `pyproject.toml`, `.gitattributes`, `CONTRIBUTING.md`, `tools/verify_all.py`, and `tests/test_publication_figures.py` enforcing zero warnings (`-W error`), AST contracts, and cross-font layout invariants.

### Fixed
- **Cross-Platform Font Glyph Fidelity (41 scripts):** Replaced all Arial-unsupported raw Unicode sub/superscripts and mathematical symbols across `fig131`, `fig145`, `fig148`, and `fig151`--`fig200` with Matplotlib mathtext at `ms.FS_MATH` (`7.2 pt`), eliminating 510 missing-glyph warnings on Windows/macOS and fixing `MathTextParser` dummy-symbol substitutions in `fig180_growth_curves.py`.
- **Shared Modules (`manuscript.py`, `journal_style.py`, `ashby.py`):**
  - `manuscript.assert_min_font` now calls `fig.canvas.draw()` first so lazy tick-formatter labels are checked against the `5.0 pt` floor, and `apply()` resets `plt.rcdefaults()` cleanly.
  - `journal_style.slope_triangle` now places the horizontal `run` label outside the triangle when `slope < 0` (`fig064_thiele.py`).
  - `ashby.bubble` renders labels on yellow `#F0E442` ellipses in dark ochre `#8A6D00` for WCAG AA text contrast (`fig075`, `fig080`, `fig081`), and `guideline` safely defaults `lab_x`.
- **Governing Physics, Chemistry & Statistics Fixes:**
  - `fig050_bode_plot.py`: Exact analytical `-3 dB` cutoff frequency for the second-order transfer function.
  - `fig053_stress_strain.py`: Exact 0.2% offset yield intersection via `brentq` and shared noisy arrays between main plot and elastic inset.
  - `fig054_cyclic_voltammetry.py`: Closed reversible diffusive cyclic voltammograms via semi-integral convolution with Nernstian peak separation and unit-labelled Randles--Sevcik inset.
  - `fig060_tauc_bandgap.py`: Direct-allowed $(\alpha h\nu)^2$ Tauc analysis for `ZnO` / `Co-doped ZnO` with smooth $C^1$ Urbach tail join and unbiased band-gap recovery.
  - `fig061_carreau_flowcurve.py`: Included the `(1 - beta)` solvent-viscosity factor in the small-$Cu$ slit-flow expansion.
  - `fig063_falkner_skan.py`: Extended the adverse-pressure-gradient shooting grid smoothly to separation ($\beta_{\mathrm{sep}} = -0.198838$).
  - `fig069_tafel.py`: Exact concentration-polarized Butler--Volmer kinetics with $i_{\mathrm{net}}(\eta = 0) = 0$.
  - `fig074_pourbaix.py`: Self-consistent Nernst triple-point closure (`< 1e-12 V`) with built-in assertion.
  - `fig082_smith_chart.py`: Exact analytical $r = 1$ matching-circle intersection $x_1 = \sqrt{13/6}$.
  - `fig087_antenna_patterns.py`: Exact first-sidelobe angle ($\theta_{\mathrm{sl}} \approx 69.1^\circ$, `-12.80 dB`) solved via `brentq`.
  - `fig097_pz_material_balance.py`: Distinct dashed extrapolation segment to OGIP.
  - `fig110_dose_response_ci.py`: Student-$t$ critical quantile ($t_{0.975, 23}$) for 4PL $\log_{10}\mathrm{IC}_{50}$ confidence intervals.
  - `fig148_hh_traces_scalebars.py`: Removable-singularity guard (`expm1`) at $V = -40, -55\text{ mV}$ and enlarged `50 mV` voltage scale bar.
  - `fig176_epidemic_curve_rt.py`, `fig194_vibration_absorber.py`, `fig199_event_study_did.py`, `fig200_algorithm_scaling.py`: Exact `s0` SEIR final-size factor, Den Hartog damping ratio notation, nested-FE cluster DoF factor, and local Quicksort chord-slope alignment.
- **Visual Collision & Spine-Clearance Refinements:** Eliminated label-curve and spine collisions across `fig013`, `fig027`, `fig058`, `fig061`, `fig062`, `fig064`, `fig065`, `fig066`, `fig068`, `fig071`, `fig073`, `fig074`, `fig079`, `fig083`, `fig084`, `fig085`, `fig086`, `fig088`, `fig089`, `fig092`, `fig094`, `fig095`, `fig098`, `fig100`, `fig137`, `fig142`, `fig152`, `fig155`, `fig156`, `fig162`, `fig169`, and `fig188`, and added `plt.close(fig)` across all 200 scripts.
- **Packaging & Dependencies:** Relaxed `matplotlib~=3.10.0` to `matplotlib>=3.9,<4` for forward compatibility with Matplotlib 3.11+, and updated `build_guide.py` to refresh stale thumbnails by modification time with explicit UTF-8 file I/O.

## [3.0.0] - 2026-10-07

### Added
- Expanded library to 200 standalone figure scripts (`fig001`--`fig200`) with `figures/manuscript.py` exact-millimetre layout helpers (`fig101`--`fig200`), 8 gallery contact sheets, and typeset companion PDF guide (`figures/figure_guide.pdf`).
