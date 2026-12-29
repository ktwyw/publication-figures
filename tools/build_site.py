"""Build the static interactive web gallery and craft guide in _site/.

Usage:
    python tools/build_site.py
"""

from __future__ import annotations

import html
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGDIR = ROOT / "figures"
GALDIR = ROOT / "gallery"
SITEDIR = ROOT / "_site"

PAT = re.compile(r"^- `(fig(\d{3})_[a-z0-9_]+)\.py` \u2014 (.+)$")

TITLES = {
    "curve_fit": "Data + model fit",
    "multipanel": "Four-panel composite",
    "regression_ci": "Linear regression with 95% CI",
    "bars_stats": "Bars with raw points and brackets",
    "heatmap": "Annotated correlation heatmap",
    "raincloud": "Raincloud plot",
    "kaplan_meier": "Kaplan\u2013Meier survival",
    "volcano": "Volcano plot",
    "spectrum_inset": "Spectrum with zoom inset",
    "loglog_powerlaw": "Log-log power law + residuals",
    "image_scalebar": "Micrograph with scale bar",
    "forest_plot": "Meta-analysis forest plot",
    "roc_curves": "ROC curves with Youden point",
    "joint_marginals": "Scatter with KDE marginals",
    "clustered_heatmap": "Clustered heatmap + dendrograms",
    "paired_slope": "Paired slope chart",
    "contour_map": "2-D response surface contours",
    "bland_altman": "Bland\u2013Altman comparison",
    "ridgeline": "Seasonal ridgeline densities",
    "coefficients": "Regression coefficient comparison",
    "stacked_composition": "Stacked shares with direct labels",
    "streamplot": "Potential-flow streamlines",
    "wind_rose": "Polar wind rose",
    "qq_plot": "Normal Q\u2013Q plot with envelope",
    "calibration": "Probabilistic calibration curve",
    "sankey": "Two-stage Sankey diagram",
    "pca_biplot": "PCA biplot with 95% ellipses",
    "waterfall": "Drivers waterfall chart",
    "time_series_events": "Event-annotated time series",
    "fan_chart": "Forecast fan chart",
    "upset": "UpSet set-intersection matrix",
    "dose_response": "4-parameter logistic dose\u2013response",
    "confusion_matrix": "Row-normalised confusion matrix",
    "training_curves": "Multi-seed ML training curves",
    "manhattan": "GWAS Manhattan plot",
    "ternary": "Ternary composition diagram",
    "raster_psth": "Spike raster + PSTH",
    "small_multiples": "Trend-sorted small multiples",
    "ecdf_comparison": "ECDF comparison with KS gap",
    "carpet_plot": "Hour x day demand carpet plot",
    "dumbbell": "Two-period dumbbell chart",
    "split_violin": "Split violin comparison",
    "broken_axis": "Broken y-axis bar chart",
    "hexbin_density": "Log-density hexbin + gate",
    "funnel_plot": "Contour-enhanced funnel plot",
    "bubble_chart": "Bubble chart with area legend",
    "superplot": "Replicate-aware SuperPlot",
    "tornado": "One-way sensitivity tornado",
    "energy_levels": "Jablonski energy-level diagram",
    "bode_plot": "Second-order Bode diagram",
    "xrd": "Stacked powder XRD",
    "tga_dsc": "Twin-axis TGA\u2013DSC thermogram",
    "stress_strain": "Stress\u2013strain + 0.2% offset yield",
    "cyclic_voltammetry": "Diffusive cyclic voltammetry",
    "nyquist_eis": "Nyquist EIS + Randles circuit",
    "isotherm_psd": "Type-IV isotherm + BJH pores",
    "arrhenius": "Arrhenius plot with \u00b0C top axis",
    "phase_diagram": "Binary eutectic phase diagram",
    "ftir_stack": "Stacked FTIR spectra",
    "tauc_bandgap": "Direct-gap Tauc plot",
    "carreau_flowcurve": "Carreau slit-flow curves",
    "moody": "Colebrook Moody chart",
    "falkner_skan": "Falkner\u2013Skan boundary layers",
    "thiele": "Thiele effectiveness factor",
    "rtd_tanks": "Tanks-in-series RTD",
    "vdw_maxwell": "Van der Waals + Maxwell lobes",
    "transient_conduction": "Transient slab conduction",
    "mccabe_thiele": "McCabe\u2013Thiele stage stepping",
    "tafel": "Butler\u2013Volmer Tafel plot",
    "breakthrough": "Fixed-bed breakthrough curves",
    "ellingham": "Oxide Ellingham diagram",
    "ttt": "Isothermal TTT diagram",
    "common_tangent": "Regular-solution common tangent",
    "pourbaix": "Fe\u2013H2O Pourbaix diagram",
    "ashby": "Ashby chart: modulus\u2013density",
    "residue_curves": "Ternary residue curve map",
    "hallpetch_weibull": "Hall\u2013Petch + Weibull analysis",
    "evans": "Evans mixed-potential diagram",
    "cstr_multiplicity": "Van Heerden CSTR multiplicity",
    "ashby_strength_density": "Ashby chart: strength\u2013density",
    "ashby_toughness_modulus": "Ashby chart: toughness\u2013modulus",
    "smith_chart": "Smith chart impedance match",
    "ber_waterfall": "Digital modulation BER curves",
    "buckley_leverett": "Buckley\u2013Leverett waterflood",
    "mohr_coulomb": "Mohr\u2013Coulomb failure envelope",
    "streeter_phelps": "Streeter\u2013Phelps oxygen sag",
    "antenna_patterns": "Phased-array polar patterns",
    "roofline_amdahl": "Roofline + Amdahl/Gustafson",
    "arps_decline": "Arps production decline family",
    "influence_lines": "Beam influence lines",
    "response_spectrum": "Seismic SDOF response spectrum",
    "activated_sludge": "Monod chemostat washout",
    "planck_blackbody": "Planck spectra + Wien locus",
    "qho_wavefunctions": "Quantum harmonic oscillator",
    "titration_curves": "Exact acid\u2013base titration",
    "eye_diagram": "Raised-cosine eye diagrams",
    "pz_material_balance": "Gas p/Z material balance",
    "terzaghi_consolidation": "Terzaghi pore-pressure series",
    "double_slit": "Double-slit missing orders",
    "carnot_cycle": "Carnot cycle in p\u2013V and T\u2013s",
    "grouped_bars_planned": "Grouped bars, Holm P values",
    "tumour_growth_arms": "Longitudinal growth by arm",
    "volcano_bh": "BH-adjusted volcano plot",
    "clustermap_annotated": "Condition-annotated clustermap",
    "raincloud_kruskal": "Raincloud + Kruskal\u2013Wallis",
    "regression_marginals": "OLS regression + KDE marginals",
    "km_confidence_bands": "Kaplan\u2013Meier Greenwood bands",
    "subgroup_forest": "Clinical subgroup forest plot",
    "roc_pr_bootstrap": "ROC + PR with bootstrap CIs",
    "dose_response_ci": "4PL dose\u2013response IC50 CIs",
    "embedding_dotplot": "Single-cell embedding + dot plot",
    "composition_diversity": "Microbiome stack + diversity",
    "response_surface_fit": "Quadratic response-surface fit",
    "manhattan_loci": "Manhattan plot, fine-mapped loci",
    "paired_estimation": "Gardner\u2013Altman paired estimation",
    "model_benchmark": "Four-panel ML benchmark",
    "xrd_annealing": "In-situ XRD annealing stack",
    "raster_psth_sem": "Trial raster + s.e.m. PSTH",
    "image_plate_quant": "Microscopy plate + quantification",
    "hero_composite": "Asymmetric multi-panel composite",
    "radar_benchmark": "Multi-axis radar benchmark",
    "critical_difference": "Dem\u0161ar critical-difference chart",
    "pareto_front": "Bi-objective Pareto frontier",
    "parallel_coordinates": "Hyperparameter parallel axes",
    "shap_beeswarm": "SHAP feature-attribution swarm",
    "gp_regression": "Exact Gaussian-process posterior",
    "genome_tracks": "Multi-track genome locus view",
    "sequence_logo": "Information-content sequence logo",
    "oncoprint": "Memo-sorted somatic oncoprint",
    "lollipop_mutations": "Domain mutation lollipop chart",
    "hic_contact_triangle": "Rotated Hi-C contact map",
    "tree_trait_heatmap": "Ultrametric tree + trait matrix",
    "swimmer_plot": "Clinical trial swimmer plot",
    "response_waterfall": "RECIST tumour response waterfall",
    "consort_flow": "CONSORT trial flow diagram",
    "competing_risks_cif": "Aalen\u2013Johansen competing risks",
    "decision_curve": "Net-benefit decision curve",
    "specification_curve": "Multiverse specification curve",
    "chord_diagram": "Directed flow chord diagram",
    "network_communities": "Modular network communities",
    "euler_proportional": "Area-proportional Euler circles",
    "treemap_squarified": "Bruls squarified treemap",
    "streamgraph": "Symmetric-wiggle streamgraph",
    "bump_chart": "Multi-year rank bump chart",
    "spectrogram_chirp": "STFT chirp spectrogram",
    "corner_posterior": "MCMC posterior corner plot",
    "phase_portrait_fhn": "FitzHugh\u2013Nagumo phase plane",
    "hh_traces_scalebars": "Hodgkin\u2013Huxley action potential",
    "image_zoom_profile": "Image zoom + intensity profile",
    "energy_landscape_3d": "3-D free-energy surface + map",
    "hr_diagram": "Hertzsprung\u2013Russell diagram",
    "transit_light_curve": "Exoplanet transit light curve",
    "galaxy_rotation_curve": "Galaxy rotation decomposition",
    "sky_map_mollweide": "Mollweide all-sky density map",
    "hohmann_transfer": "Hohmann vs bi-elliptic transfer",
    "skewt_logp": "Thermodynamic Skew-T log-P",
    "ts_diagram": "EOS-80 T\u2013S diagram + cabbeling",
    "seasonal_decomposition": "Additive STL-style decomposition",
    "seismic_record_section": "Refraction seismic record section",
    "stereonet": "Lambert equal-area stereonet",
    "band_structure_dos": "Graphene bands + van Hove DOS",
    "ising_transition": "2-D Ising Onsager transition",
    "bloch_sphere_rabi": "Bloch sphere + Rabi oscillations",
    "wigner_cat_state": "Schr\u00f6dinger-cat Wigner function",
    "phonon_dispersion": "Diatomic chain phonon branches",
    "mass_peak_pulls": "Invariant-mass peak + pulls",
    "limit_bands": "CLs Brazil-band exclusion limit",
    "gaussian_beam": "Paraxial Gaussian beam waist",
    "decay_chain_bateman": "Bateman serial decay ingrowth",
    "binding_energy": "Weizs\u00e4cker nuclear binding curve",
    "nmr_multiplets": "First-order 1H NMR multiplets",
    "chromatogram": "HPLC chromatogram + resolution",
    "enzyme_inhibition": "Competitive enzyme inhibition",
    "isotope_pattern": "Exact mass-spec isotope envelope",
    "ramachandran": "Backbone Ramachandran regions",
    "epidemic_curve_rt": "SEIR epidemic + renewal R_t",
    "predator_prey": "Lotka\u2013Volterra invariant contours",
    "rarefaction": "Hurlbert rarefaction + SAD",
    "genetic_drift": "Wright\u2013Fisher drift trajectories",
    "growth_curves": "Gompertz & Baranyi growth fits",
    "psychometric_function": "2AFC psychometric Weibull fit",
    "eeg_topomap": "ERP butterfly + scalp topomap",
    "tuning_curves": "Von Mises tuning + Fisher info",
    "pharmacokinetics": "Two-compartment oral dosing PK",
    "pv_loop": "Time-varying elastance P\u2013V loops",
    "root_locus": "Evans control root-locus chart",
    "step_response_specs": "Second-order step specifications",
    "filter_design": "Butterworth/Chebyshev/Elliptic",
    "pv_module_curves": "Single-diode solar I\u2013V & P\u2013V",
    "load_duration_dispatch": "Screening curves + merit dispatch",
    "vn_diagram": "Aerodynamic V\u2013n gust envelope",
    "oblique_shock_chart": "Supersonic theta\u2013beta\u2013Mach chart",
    "fatigue_sn_goodman": "Basquin\u2013Coffin S\u2013N + Haigh map",
    "vibration_absorber": "Den Hartog tuned mass damper",
    "shear_moment_diagram": "Singularity-function beam V & M",
    "psychrometric_chart": "ASHRAE psychrometric process",
    "pump_system_curves": "Centrifugal pump + affinity laws",
    "lorenz_gini": "Lorenz inequality + Gini index",
    "event_study_did": "Dynamic event-study DiD leads/lags",
    "algorithm_scaling": "Empirical sorting complexity",
}

SECTIONS_META = [
    ("A", 1, 50, "Statistical & General Data Graphics"),
    ("B", 51, 60, "Chemistry & Materials Characterization"),
    ("C", 61, 61, "Case Study: Journal Theory Reproduction"),
    ("D", 62, 67, "Transport Phenomena & Reactors"),
    ("E", 68, 73, "Chemical & Materials Engineering Classics"),
    ("F", 74, 79, "Electrochemistry, Stability & Selection"),
    ("G", 80, 81, "Ashby Charts on Shared Module"),
    ("H", 82, 100, "Across Science & Engineering"),
    ("I", 101, 120, "Exact-Size Manuscript Panels"),
    ("J", 121, 150, "Evidence Panels Across Fields"),
    ("K", 151, 200, "Second Tour of Science & Engineering"),
]

DOMAIN_BY_NUM = {
    **{n: "Statistics & Data" for n in range(1, 51)},
    1: "Biochemistry", 7: "Clinical & Survival", 8: "Genomics & Omics",
    9: "Spectroscopy", 10: "Signal Processing", 11: "Microscopy",
    12: "Clinical & Survival", 13: "Machine Learning", 15: "Genomics & Omics",
    17: "Chemical Engineering", 18: "Clinical & Survival", 21: "Energy & Climate",
    22: "Fluid Mechanics", 23: "Energy & Climate", 25: "Machine Learning",
    26: "Energy & Climate", 28: "Energy & Climate", 29: "Environmental",
    30: "Energy & Climate", 31: "Genomics & Omics", 32: "Pharmacology",
    33: "Machine Learning", 34: "Machine Learning", 35: "Genomics & Omics",
    36: "Earth & Geo", 37: "Neuroscience", 40: "Energy & Climate",
    43: "Microbiology", 44: "Cell Biology", 45: "Clinical & Survival",
    47: "Cell Biology", 48: "Decision & Economics", 49: "Chemical Physics",
    50: "Control & Signals",
    51: "Materials Science", 52: "Materials Science", 53: "Mechanics & Structures",
    54: "Electrochemistry", 55: "Electrochemistry", 56: "Materials Science",
    57: "Chemical Physics", 58: "Materials Science", 59: "Spectroscopy",
    60: "Materials Science", 61: "Rheology & Fluids", 62: "Fluid Mechanics",
    63: "Fluid Mechanics", 64: "Chemical Engineering", 65: "Chemical Engineering",
    66: "Thermodynamics", 67: "Heat Transfer", 68: "Chemical Engineering",
    69: "Electrochemistry", 70: "Chemical Engineering", 71: "Materials Science",
    72: "Materials Science", 73: "Thermodynamics", 74: "Electrochemistry",
    75: "Materials Science", 76: "Chemical Engineering", 77: "Materials Science",
    78: "Electrochemistry", 79: "Chemical Engineering", 80: "Materials Science",
    81: "Materials Science", 82: "Electrical & RF", 83: "Electrical & RF",
    84: "Petroleum & Subsurface", 85: "Earth & Geo", 86: "Environmental",
    87: "Electrical & RF", 88: "Computing & Algorithms", 89: "Petroleum & Subsurface",
    90: "Mechanics & Structures", 91: "Mechanics & Structures", 92: "Chemical Engineering",
    93: "Quantum & Physics", 94: "Quantum & Physics", 95: "Analytical Chemistry",
    96: "Electrical & RF", 97: "Petroleum & Subsurface", 98: "Earth & Geo",
    99: "Optics & Photonics", 100: "Thermodynamics",
    101: "Statistics & Data", 102: "Clinical & Survival", 103: "Genomics & Omics",
    104: "Genomics & Omics", 105: "Statistics & Data", 106: "Statistics & Data",
    107: "Clinical & Survival", 108: "Clinical & Survival", 109: "Machine Learning",
    110: "Pharmacology", 111: "Genomics & Omics", 112: "Microbiology",
    113: "Chemical Engineering", 114: "Genomics & Omics", 115: "Statistics & Data",
    116: "Machine Learning", 117: "Materials Science", 118: "Neuroscience",
    119: "Microscopy", 120: "Electrochemistry",
    121: "Machine Learning", 122: "Machine Learning", 123: "Machine Learning",
    124: "Machine Learning", 125: "Machine Learning", 126: "Machine Learning",
    127: "Genomics & Omics", 128: "Genomics & Omics", 129: "Genomics & Omics",
    130: "Genomics & Omics", 131: "Genomics & Omics", 132: "Ecology & Evolution",
    133: "Clinical & Survival", 134: "Clinical & Survival", 135: "Clinical & Survival",
    136: "Clinical & Survival", 137: "Clinical & Survival", 138: "Statistics & Data",
    139: "Networks & Flows", 140: "Networks & Flows", 141: "Statistics & Data",
    142: "Networks & Flows", 143: "Networks & Flows", 144: "Statistics & Data",
    145: "Control & Signals", 146: "Statistics & Data", 147: "Neuroscience",
    148: "Neuroscience", 149: "Microscopy", 150: "Chemical Physics",
    151: "Astronomy & Space", 152: "Astronomy & Space", 153: "Astronomy & Space",
    154: "Astronomy & Space", 155: "Astronomy & Space",
    156: "Earth & Geo", 157: "Earth & Geo", 158: "Energy & Climate",
    159: "Earth & Geo", 160: "Earth & Geo",
    161: "Quantum & Physics", 162: "Quantum & Physics", 163: "Quantum & Physics",
    164: "Quantum & Physics", 165: "Quantum & Physics",
    166: "Quantum & Physics", 167: "Quantum & Physics", 168: "Optics & Photonics",
    169: "Quantum & Physics", 170: "Quantum & Physics",
    171: "Spectroscopy", 172: "Analytical Chemistry", 173: "Biochemistry",
    174: "Analytical Chemistry", 175: "Biochemistry",
    176: "Ecology & Evolution", 177: "Ecology & Evolution", 178: "Ecology & Evolution",
    179: "Ecology & Evolution", 180: "Microbiology",
    181: "Neuroscience", 182: "Neuroscience", 183: "Neuroscience",
    184: "Pharmacology", 185: "Physiology",
    186: "Control & Signals", 187: "Control & Signals", 188: "Control & Signals",
    189: "Energy & Climate", 190: "Energy & Climate",
    191: "Aerospace & Gas Dynamics", 192: "Aerospace & Gas Dynamics",
    193: "Mechanics & Structures", 194: "Mechanics & Structures",
    195: "Mechanics & Structures",
    196: "Thermodynamics", 197: "Fluid Mechanics",
    198: "Decision & Economics", 199: "Decision & Economics",
    200: "Computing & Algorithms",
}

TAGMAP = [
    ("inset", "inset axes"),
    ("gridspec", "GridSpec"),
    ("rasteriz", "rasterized layer"),
    ("polar", "polar projection"),
    ("secondary", "secondary axis"),
    ("brentq", "brentq root-finding"),
    ("solve_ivp", "ODE shooting"),
    ("shooting", "ODE shooting"),
    ("series", "eigenseries"),
    ("colorbar", "colorbar"),
    ("log-log", "log-log scaling"),
    ("semilog", "semilog axis"),
    ("log ", "log axis"),
    ("legend", "custom legend"),
    ("annotat", "direct annotation"),
    ("label", "direct labels"),
    ("assert", "self-checking assert"),
    ("check", "self-checking assert"),
    ("fill", "shaded band"),
    ("shad", "shaded band"),
    ("envelope", "confidence envelope"),
    ("tangent", "tangency construction"),
    ("contour", "contour field"),
    ("twin", "twin axes"),
    ("aspect", "aspect-matched angle"),
]

FAILURE_PATTERNS = [
    (
        "Escape sequences in raw strings",
        r'Writing \u00b5 inside r"..." prints the six literal characters instead of the micro sign. Use normal strings for Unicode literals and reserve raw strings for LaTeX backslashes.',
        [1, 57],
    ),
    (
        "Aspect-blind slope labels",
        "Rotating a line label by arctan(slope) ignores the rendered unit or decade aspect ratio, causing the text to slash across its own curve. Compute visual angles from rendered axes bounds (automated in ashby.slope_angle).",
        [61, 69, 75, 80, 88],
    ),
    (
        "Insets placed over active data",
        "Zoom insets dropped blindly into upper corners occlude shoulders, legends, or inflection points. Place insets in verified empty quadrants or promote them to dedicated panels.",
        [9, 53, 54, 188],
    ),
    (
        "Legend swatch collisions with curves",
        "Automatic legend placement checks point clouds poorly against continuous lines and shaded bands. Prefer direct curve labels in each series' own colour where the family separates.",
        [21, 70, 102],
    ),
    (
        "Nonlinear secondary axes and minor-tick explosion",
        "A reciprocal or 1/d^2 transform on secondary_xaxis can ask Matplotlib's minor locator to enumerate millions of ticks toward infinity. Explicitly disable minor ticks on nonlinear secondary axes.",
        [57, 77],
    ),
    (
        "Stiff boundary-layer shooting without terminal events",
        "Shooting Falkner-Skan or reaction-diffusion ODEs diverges exponentially past the outer boundary when a trial shear is slightly off. Attach terminal blow-up events to solve_ivp so brentq brackets cleanly.",
        [63],
    ),
    (
        "One sign error, four visual symptoms",
        "A single sign slip in one Nernst triple-point relation simultaneously truncated a stability line, left an unclosed gap, and twisted a filled polygon into a bow-tie. Multiple visual artifacts usually share one algebraic root.",
        [74],
    ),
    (
        "Positional tuple unpack spilling into keyword arguments",
        "Calling helper(ax, *row[1:], label=row[0]) silently collides or overwrites parameters whenever a tuple gains an extra column. Unpack named fields explicitly.",
        [75, 80, 81],
    ),
    (
        "Equilibrium crawl collapsing index-based trajectory arrows",
        "Phase-plane and residue-curve trajectories slow exponentially near fixed points, so fixed array-index arrow steps shrink to zero length and rotate arbitrarily. Anchor direction arrows by arc-length or mid-descent value.",
        [76, 147, 177],
    ),
    (
        "Symbolic margin markers crashing into tick numerals",
        "Placing threshold symbols (S_wc, sigma_1, t_c) just below the x-axis collides directly with tick labels. Anchor symbolic markers inside the frame above the spine with thin ticks or leaders.",
        [84, 85, 86],
    ),
    (
        "Labelling converging curve families at their confluence",
        "Dissolved-oxygen sag curves and titration tails converge at large x, stacking right-edge labels on top of one another. Place direct labels inside the fan where vertical separation is widest.",
        [86, 95],
    ),
    (
        "Guide-line crossover label corridors",
        "Two merit-index guidelines with different slopes swap vertical order where they cross; a label offset chosen on the left collides on the right. Choose label x-anchors away from crossover zones.",
        [80, 81],
    ),
    (
        "Nonlocal helper preconditions",
        "Calling a log-space geometry helper before setting log scales passes linear autoscale limits into log10, surfacing downstream as a cryptic font-renderer NaN exception.",
        [88],
    ),
    (
        "Assuming Matplotlib mathtext is full AMS-LaTeX",
        r"Macros such as \tfrac or \DeclareMathOperator work in pdflatex but raise fatal parse errors in Matplotlib's built-in mathtext engine. Stick to portable \frac, \mathrm, and \langle/\rangle.",
        [94, 163],
    ),
    (
        "Pointing leader arrows at convenient coordinates instead of ink",
        "Aiming an annotation at a rounded (x, y) coordinate rather than evaluating the curve y(x) leaves arrow tips floating in white space or touching the wrong branch.",
        [53, 87, 93],
    ),
    (
        "Algebraic label-curve coincidences",
        "Choosing a fixed vertical offset that accidentally matches a Henderson-Hasselbalch shift or unit dilution point (D*X = X at D = 1) plants labels directly on curves. Check label coordinates algebraically.",
        [92, 95],
    ),
    (
        "Unicode sub/superscripts vanishing in Arial and Helvetica",
        r"Linux CI lacks Arial and falls back to DejaVu Sans, which carries U+2070-U+209F, sun symbols, and angle brackets; Windows and macOS resolve Arial first and drop those glyphs (or print a dummy symbol when raw \u207b mixes with $...$). Use mathtext ($R_{\odot}$, cm$^{-2}$) at FS_MATH (7.2 pt) so sub/superscripts stay above 5 pt on every OS.",
        [131, 148, 151, 156, 180, 200],
    ),
]


def section_for(num: int) -> tuple[str, str]:
    for code, lo, hi, title in SECTIONS_META:
        if lo <= num <= hi:
            return code, title
    return "K", "Extended Catalog"


def infer_tags(num: int, desc: str) -> list[str]:
    low = desc.lower()
    got: list[str] = []
    if num >= 101:
        got.append("exact-mm canvas")
    elif 61 <= num <= 100:
        got.append("journal_style" if num not in (75, 80, 81) else "ashby module")
    for needle, label in TAGMAP:
        if needle in low and label not in got:
            got.append(label)
        if len(got) >= 4:
            break
    if "self-checking assert" not in got:
        got.append("self-checking assert")
    return got[:4]


def build() -> None:
    readme = (FIGDIR / "README.md").read_text(encoding="utf-8")
    raw_entries: list[tuple[int, str, str]] = []
    for line in readme.splitlines():
        m = PAT.match(line)
        if m:
            raw_entries.append((int(m.group(2)), m.group(1), m.group(3)))
    raw_entries.sort()
    assert len(raw_entries) >= 200, f"Expected >=200 entries, got {len(raw_entries)}"

    if SITEDIR.exists():
        shutil.rmtree(SITEDIR)
    for sub in ("thumbs", "highres", "pdf", "code"):
        (SITEDIR / sub).mkdir(parents=True, exist_ok=True)
    (SITEDIR / ".nojekyll").write_text("", encoding="utf-8")

    # Copy shared style and helper modules
    shared_files = ["publication.mplstyle", "journal_style.py", "ashby.py", "manuscript.py"]
    for sf in shared_files:
        shutil.copy2(FIGDIR / sf, SITEDIR / "code" / sf)

    guide_pdf = FIGDIR / "figure_guide.pdf"
    if guide_pdf.exists():
        shutil.copy2(guide_pdf, SITEDIR / "figure_guide.pdf")

    records = []
    highres_count = 0
    pdf_count = 0
    for num, stem, desc in raw_entries:
        slug = stem.split("_", 1)[1]
        title = TITLES.get(slug, slug.replace("_", " ").capitalize())
        sec_code, sec_title = section_for(num)
        domain = DOMAIN_BY_NUM.get(num, "Science & Engineering")
        tags = infer_tags(num, desc)

        thumb_src = GALDIR / "thumbs" / f"{stem}.png"
        if not thumb_src.exists():
            thumb_src = FIGDIR / f"{stem}.png"
        shutil.copy2(thumb_src, SITEDIR / "thumbs" / f"{stem}.png")

        shutil.copy2(FIGDIR / f"{stem}.py", SITEDIR / "code" / f"{stem}.py")

        png_src = FIGDIR / f"{stem}.png"
        has_highres = png_src.exists()
        if has_highres:
            shutil.copy2(png_src, SITEDIR / "highres" / f"{stem}.png")
            highres_count += 1

        pdf_src = FIGDIR / f"{stem}.pdf"
        has_pdf = pdf_src.exists()
        if has_pdf:
            shutil.copy2(pdf_src, SITEDIR / "pdf" / f"{stem}.pdf")
            pdf_count += 1

        records.append(
            {
                "num": num,
                "id": f"fig{num:03d}",
                "stem": stem,
                "title": title,
                "desc": desc,
                "sec": sec_code,
                "secTitle": sec_title,
                "domain": domain,
                "tags": tags,
                "img": f"highres/{stem}.png" if has_highres else f"thumbs/{stem}.png",
                "thumb": f"thumbs/{stem}.png",
                "pdf": f"pdf/{stem}.pdf" if has_pdf else "",
                "code": f"code/{stem}.py",
            }
        )

    sections_payload = [
        {
            "code": c,
            "range": f"{lo}" if lo == hi else f"{lo}\u2013{hi}",
            "title": t,
            "count": sum(1 for r in records if r["sec"] == c),
        }
        for c, lo, hi, t in SECTIONS_META
    ]

    patterns_html = []
    for idx, (ptitle, pbody, figs) in enumerate(FAILURE_PATTERNS, start=1):
        chips = " ".join(
            f'<button class="fig-chip" onclick="openFigureByNum({fn})">fig{fn:03d}</button>'
            for fn in figs
        )
        patterns_html.append(
            f"""
            <article class="craft-card">
              <div class="pattern-head">
                <span class="pattern-num">Pattern {idx:02d}</span>
                <h3>{html.escape(ptitle)}</h3>
              </div>
              <p>{html.escape(pbody)}</p>
              <div class="chip-row">{chips}</div>
            </article>
            """
        )

    index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Two Hundred Publication-Quality Figures — Interactive Gallery &amp; Craft Guide</title>
  <meta name="description" content="200 standalone, equation-derived, self-checking Matplotlib scripts with shared publication layout modules and an illustrated craft guide by Yanwei Wang.">
  <style>
    :root {{
      --bg: #f8fafc;
      --surface: #ffffff;
      --surface-alt: #f1f5f9;
      --border: #e2e8f0;
      --border-strong: #cbd5e1;
      --ink: #0f172a;
      --ink-muted: #475569;
      --accent: #0072B2;
      --accent-soft: #e0f2fe;
      --accent-ink: #0369a1;
      --vermillion: #D55E00;
      --green: #009E73;
      --code-bg: #0f172a;
      --code-ink: #e2e8f0;
      --shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 4px 12px rgba(15, 23, 42, 0.04);
      --radius: 10px;
    }}
    [data-theme="dark"] {{
      --bg: #0b1120;
      --surface: #111827;
      --surface-alt: #1e293b;
      --border: #1f2937;
      --border-strong: #334155;
      --ink: #f1f5f9;
      --ink-muted: #94a3b8;
      --accent: #38bdf8;
      --accent-soft: rgba(56, 189, 248, 0.14);
      --accent-ink: #7dd3fc;
      --code-bg: #030712;
      --code-ink: #e5e7eb;
      --shadow: 0 2px 10px rgba(0, 0, 0, 0.35);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.55;
    }}
    a {{ color: var(--accent); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    .wrap {{ max-width: 1340px; margin: 0 auto; padding: 0 1.25rem; }}
    header.hero {{
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 1.6rem 0 0;
    }}
    .hero-top {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 1rem;
    }}
    .hero h1 {{
      margin: 0;
      font-size: clamp(1.45rem, 2.5vw, 2.05rem);
      letter-spacing: -0.02em;
    }}
    .hero-sub {{
      margin: 0.4rem 0 0;
      color: var(--ink-muted);
      max-width: 78ch;
      font-size: 0.96rem;
    }}
    .author-line {{
      margin-top: 0.45rem;
      font-size: 0.85rem;
      color: var(--ink-muted);
    }}
    .hero-actions {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
      align-items: center;
    }}
    .btn {{
      display: inline-flex;
      align-items: center;
      gap: 0.4rem;
      padding: 0.48rem 0.85rem;
      border-radius: 7px;
      font-size: 0.85rem;
      font-weight: 600;
      border: 1px solid var(--border-strong);
      background: var(--surface);
      color: var(--ink);
      cursor: pointer;
      transition: all 0.14s ease;
      text-decoration: none;
    }}
    .btn:hover {{ border-color: var(--accent); color: var(--accent); text-decoration: none; }}
    .btn-primary {{
      background: var(--accent);
      border-color: var(--accent);
      color: #ffffff;
    }}
    .btn-primary:hover {{ opacity: 0.92; color: #ffffff; }}
    .stat-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 1.25rem;
      margin-top: 1.1rem;
      padding: 0.75rem 1rem;
      background: var(--surface-alt);
      border-radius: 8px;
      font-size: 0.84rem;
      color: var(--ink-muted);
    }}
    .stat-strip strong {{ color: var(--ink); }}
    nav.tabs {{
      display: flex;
      gap: 0.25rem;
      margin-top: 1.2rem;
      overflow-x: auto;
    }}
    .tab-btn {{
      padding: 0.65rem 1rem;
      background: transparent;
      border: none;
      border-bottom: 2px solid transparent;
      color: var(--ink-muted);
      font-weight: 600;
      font-size: 0.9rem;
      cursor: pointer;
      white-space: nowrap;
    }}
    .tab-btn.active {{
      color: var(--accent);
      border-bottom-color: var(--accent);
    }}
    main {{ padding: 1.4rem 0 3.5rem; }}
    .tab-panel {{ display: none; }}
    .tab-panel.active {{ display: block; }}
    .controls {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 1rem;
      margin-bottom: 1.2rem;
      box-shadow: var(--shadow);
    }}
    .search-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.65rem;
      align-items: center;
    }}
    .search-input {{
      flex: 1 1 280px;
      padding: 0.58rem 0.85rem;
      border: 1px solid var(--border-strong);
      border-radius: 7px;
      background: var(--bg);
      color: var(--ink);
      font-size: 0.92rem;
    }}
    .select-input {{
      padding: 0.56rem 0.75rem;
      border: 1px solid var(--border-strong);
      border-radius: 7px;
      background: var(--bg);
      color: var(--ink);
      font-size: 0.88rem;
    }}
    .sec-pills {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.4rem;
      margin-top: 0.8rem;
    }}
    .pill {{
      padding: 0.3rem 0.62rem;
      border-radius: 999px;
      border: 1px solid var(--border-strong);
      background: var(--surface);
      color: var(--ink-muted);
      font-size: 0.78rem;
      font-weight: 600;
      cursor: pointer;
    }}
    .pill.active {{
      background: var(--accent);
      border-color: var(--accent);
      color: #ffffff;
    }}
    .results-meta {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin: 0 0 0.85rem;
      font-size: 0.86rem;
      color: var(--ink-muted);
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(255px, 1fr));
      gap: 1rem;
    }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      overflow: hidden;
      box-shadow: var(--shadow);
      cursor: pointer;
      display: flex;
      flex-direction: column;
      transition: transform 0.14s ease, border-color 0.14s ease;
    }}
    .card:hover {{
      transform: translateY(-2px);
      border-color: var(--accent);
    }}
    .thumb-box {{
      background: #ffffff;
      aspect-ratio: 4 / 3;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 0.55rem;
      border-bottom: 1px solid var(--border);
    }}
    .thumb-box img {{
      max-width: 100%;
      max-height: 100%;
      object-fit: contain;
    }}
    .card-body {{
      padding: 0.75rem 0.85rem 0.85rem;
      display: flex;
      flex-direction: column;
      gap: 0.35rem;
      flex: 1;
    }}
    .card-meta {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.74rem;
      font-weight: 700;
      color: var(--accent-ink);
    }}
    .badge {{
      padding: 0.12rem 0.45rem;
      border-radius: 4px;
      background: var(--accent-soft);
      color: var(--accent-ink);
      font-weight: 600;
      font-size: 0.72rem;
    }}
    .card-title {{
      margin: 0;
      font-size: 0.94rem;
      font-weight: 700;
      color: var(--ink);
    }}
    .card-desc {{
      margin: 0;
      font-size: 0.8rem;
      color: var(--ink-muted);
      display: -webkit-box;
      -webkit-line-clamp: 3;
      -webkit-box-orient: vertical;
      overflow: hidden;
    }}
    .craft-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(340px, 1fr));
      gap: 1rem;
    }}
    .craft-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 1.15rem 1.25rem;
      box-shadow: var(--shadow);
    }}
    .craft-card h3 {{ margin: 0 0 0.45rem; font-size: 1.02rem; }}
    .craft-card p {{ margin: 0; font-size: 0.88rem; color: var(--ink-muted); }}
    .pattern-head {{ display: flex; flex-direction: column; gap: 0.2rem; margin-bottom: 0.4rem; }}
    .pattern-num {{
      font-size: 0.73rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--vermillion);
    }}
    .chip-row {{ display: flex; flex-wrap: wrap; gap: 0.35rem; margin-top: 0.7rem; }}
    .fig-chip {{
      padding: 0.18rem 0.5rem;
      border-radius: 5px;
      border: 1px solid var(--border-strong);
      background: var(--surface-alt);
      color: var(--ink);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.75rem;
      cursor: pointer;
    }}
    .fig-chip:hover {{ border-color: var(--accent); color: var(--accent); }}
    .check-list {{ list-style: none; padding: 0; margin: 0.6rem 0 0; }}
    .check-list li {{
      display: flex;
      gap: 0.55rem;
      align-items: flex-start;
      padding: 0.38rem 0;
      font-size: 0.88rem;
      color: var(--ink-muted);
    }}
    .check-list input {{ margin-top: 0.24rem; accent-color: var(--accent); }}
    .modal-backdrop {{
      position: fixed;
      inset: 0;
      background: rgba(15, 23, 42, 0.72);
      display: none;
      align-items: center;
      justify-content: center;
      padding: 1rem;
      z-index: 100;
    }}
    .modal-backdrop.open {{ display: flex; }}
    .modal {{
      background: var(--surface);
      border: 1px solid var(--border-strong);
      border-radius: 12px;
      max-width: 1120px;
      width: 100%;
      max-height: 92vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
      box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45);
    }}
    .modal-head {{
      padding: 0.9rem 1.2rem;
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 0.75rem;
      flex-wrap: wrap;
    }}
    .modal-head h2 {{ margin: 0; font-size: 1.08rem; }}
    .modal-body {{
      padding: 1.1rem 1.2rem;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 1rem;
    }}
    .modal-preview {{
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.85rem;
      display: flex;
      justify-content: center;
      align-items: center;
    }}
    .modal-preview img {{
      max-width: 100%;
      max-height: 54vh;
      object-fit: contain;
    }}
    .code-panel {{
      background: var(--code-bg);
      color: var(--code-ink);
      border-radius: 8px;
      overflow: hidden;
    }}
    .code-bar {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 0.5rem 0.85rem;
      background: rgba(255, 255, 255, 0.06);
      font-size: 0.8rem;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }}
    pre.code-view {{
      margin: 0;
      padding: 0.9rem;
      overflow-x: auto;
      max-height: 38vh;
      font-size: 0.79rem;
      line-height: 1.48;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }}
    footer {{
      border-top: 1px solid var(--border);
      padding: 1.4rem 0 2.2rem;
      font-size: 0.83rem;
      color: var(--ink-muted);
      text-align: center;
    }}
  </style>
</head>
<body>
  <header class="hero">
    <div class="wrap">
      <div class="hero-top">
        <div>
          <h1>Two Hundred Publication-Quality Figures</h1>
          <p class="hero-sub">
            200 standalone, equation-derived, self-checking Matplotlib scripts spanning statistics,
            characterization, transport phenomena, electrochemistry, Ashby charts, genomics, clinical
            research, machine learning, physics, and engineering.
          </p>
          <div class="author-line">
            <strong>Yanwei Wang</strong>, School of Engineering, Nazarbayev University, Astana, Kazakhstan &middot;
            <a href="mailto:wangyanwei@gmail.com">wangyanwei@gmail.com</a> &middot;
            <a href="https://research.nu.edu.kz/en/persons/yanwei-wang/" target="_blank" rel="noopener">NU Researcher Profile</a> &middot;
            <a href="https://github.com/ktwyw" target="_blank" rel="noopener">GitHub @ktwyw</a> &middot;
            ORCID <a href="https://orcid.org/0000-0002-8488-9833" target="_blank" rel="noopener">0000-0002-8488-9833</a>
          </div>
        </div>
        <div class="hero-actions">
          <a class="btn btn-primary" href="figure_guide.pdf" target="_blank" rel="noopener">PDF Craft Guide</a>
          <a class="btn" href="https://github.com/ktwyw/publication-figures" target="_blank" rel="noopener">GitHub Repo</a>
          <button class="btn" id="themeBtn" type="button" onclick="toggleTheme()">Dark Mode</button>
        </div>
      </div>

      <div class="stat-strip">
        <span><strong>{len(records)}</strong> standalone scripts</span>
        <span><strong>{len(records)} / {len(records)}</strong> built-in <code>assert</code> self-checks</span>
        <span><strong>11</strong> thematic sections (A&ndash;K)</span>
        <span><strong>17</strong> documented failure modes</span>
        <span><strong>600-dpi PNG + vector PDF</strong> twin outputs</span>
        <span>Code: <strong>MIT</strong> &middot; Figures &amp; Guide: <strong>CC BY 4.0</strong></span>
      </div>

      <nav class="tabs" role="tablist">
        <button class="tab-btn active" data-tab="gallery" onclick="switchTab('gallery')">Interactive Gallery ({len(records)})</button>
        <button class="tab-btn" data-tab="habits" onclick="switchTab('habits')">The 8 Habits &amp; Shared Modules</button>
        <button class="tab-btn" data-tab="failures" onclick="switchTab('failures')">17 Failure Patterns</button>
        <button class="tab-btn" data-tab="checklists" onclick="switchTab('checklists')">Pre-Submission Checklists</button>
      </nav>
    </div>
  </header>

  <main class="wrap">
    <section id="tab-gallery" class="tab-panel active">
      <div class="controls">
        <div class="search-row">
          <input id="searchBox" class="search-input" type="search"
                 placeholder="Search 200 figures by number, topic, equation, domain, or Matplotlib technique (press / to focus)...">
          <select id="domainSelect" class="select-input">
            <option value="">All domains</option>
          </select>
          <button class="btn" type="button" onclick="resetFilters()">Reset</button>
        </div>
        <div id="sectionPills" class="sec-pills"></div>
      </div>

      <div class="results-meta">
        <span id="countLabel">Showing {len(records)} of {len(records)} figures</span>
        <span>Click any figure card to inspect high-resolution output, vector PDF, and full Python script</span>
      </div>

      <div id="cardGrid" class="grid"></div>
    </section>

    <section id="tab-habits" class="tab-panel">
      <div class="craft-grid">
        <article class="craft-card">
          <h3>1. One style sheet for the whole paper</h3>
          <p>Every script loads <code>publication.mplstyle</code>: single-column 3.5&ndash;4.0 in (89 mm) or double-column 7.1 in (183 mm), 7&ndash;8 pt body type, Okabe&ndash;Ito colour-blind-safe palette, outward ticks, and twin 600-dpi PNG + vector PDF outputs.</p>
          <div class="chip-row">
            <button class="fig-chip" onclick="openSharedCode('publication.mplstyle')">View publication.mplstyle</button>
          </div>
        </article>
        <article class="craft-card">
          <h3>2. Derive, never sketch</h3>
          <p>No curve in the library is hand-drawn with spline control points. Every trace is evaluated from its governing equation&mdash;Butler&ndash;Volmer kinetics, Falkner&ndash;Skan shooting, Maxwell equal-area root-finding, EOS-80 seawater density, or exact statistical estimators.</p>
          <div class="chip-row">
            <button class="fig-chip" onclick="openFigureByNum(61)">fig061</button>
            <button class="fig-chip" onclick="openFigureByNum(63)">fig063</button>
            <button class="fig-chip" onclick="openFigureByNum(66)">fig066</button>
            <button class="fig-chip" onclick="openFigureByNum(157)">fig157</button>
          </div>
        </article>
        <article class="craft-card">
          <h3>3. Physical millimetre geometry &amp; portable mathtext</h3>
          <p>Exact-size manuscript panels (<code>fig101</code>&ndash;<code>fig200</code>) fix the page in millimetres without tight cropping via <code>manuscript.py</code>, enforce a 5 pt type floor (using <code>FS_MATH = 7.2 pt</code> for sub/superscripts), and use portable mathtext glyphs across Windows, macOS, and Linux.</p>
          <div class="chip-row">
            <button class="fig-chip" onclick="openSharedCode('manuscript.py')">View manuscript.py</button>
            <button class="fig-chip" onclick="openFigureByNum(107)">fig107</button>
            <button class="fig-chip" onclick="openFigureByNum(120)">fig120</button>
          </div>
        </article>
        <article class="craft-card">
          <h3>4. Redundant, colour-blind-safe encoding</h3>
          <p>Pair colour with line style, marker geometry, or direct spatial placement so figures remain legible in grayscale print and for deuteranopia/protanopia readers. Darken text labels associated with high-luminance fills such as Okabe&ndash;Ito yellow.</p>
          <div class="chip-row">
            <button class="fig-chip" onclick="openFigureByNum(34)">fig034</button>
            <button class="fig-chip" onclick="openFigureByNum(75)">fig075</button>
            <button class="fig-chip" onclick="openSharedCode('ashby.py')">View ashby.py</button>
          </div>
        </article>
        <article class="craft-card">
          <h3>5. Direct annotation beats detached legends</h3>
          <p>When a panel holds two to five separated curves, label each directly in its own colour where the fan opens widest, and rotate sloped guideline labels from rendered axes geometry rather than raw data slopes.</p>
          <div class="chip-row">
            <button class="fig-chip" onclick="openSharedCode('journal_style.py')">View journal_style.py</button>
            <button class="fig-chip" onclick="openFigureByNum(21)">fig021</button>
            <button class="fig-chip" onclick="openFigureByNum(80)">fig080</button>
          </div>
        </article>
        <article class="craft-card">
          <h3>6. Multi-panel alignment discipline</h3>
          <p>Assign one clear claim per panel, place bold lowercase panel letters at a fixed physical point offset from the corner (never axes-fraction offsets that drift with panel width), and assert plot-area edge alignment within 1.5 pt.</p>
          <div class="chip-row">
            <button class="fig-chip" onclick="openFigureByNum(106)">fig106</button>
            <button class="fig-chip" onclick="openFigureByNum(116)">fig116</button>
            <button class="fig-chip" onclick="openFigureByNum(152)">fig152</button>
          </div>
        </article>
        <article class="craft-card">
          <h3>7. Falsifiable self-checks inside every script</h3>
          <p>All 200 scripts assert mathematical or physical landmarks at render time&mdash;Wien's locus threading Planck maxima, Carnot p&ndash;V loop work matching the T&ndash;s rectangle, Pourbaix triple points closing to machine precision, and zero text overflowing the canvas.</p>
          <div class="chip-row">
            <button class="fig-chip" onclick="openFigureByNum(74)">fig074</button>
            <button class="fig-chip" onclick="openFigureByNum(85)">fig085</button>
            <button class="fig-chip" onclick="openFigureByNum(93)">fig093</button>
            <button class="fig-chip" onclick="openFigureByNum(100)">fig100</button>
          </div>
        </article>
        <article class="craft-card">
          <h3>8. Standalone reproducibility &amp; minimal dependencies</h3>
          <p>Every figure is a self-contained Python file seeded via <code>np.random.default_rng</code> depending only on NumPy, SciPy, and Matplotlib. Complex layouts (UpSet, chord ribbons, squarified treemaps, Sankey flows, sequence logos) are coded transparently from scratch.</p>
          <div class="chip-row">
            <button class="fig-chip" onclick="openFigureByNum(26)">fig026</button>
            <button class="fig-chip" onclick="openFigureByNum(31)">fig031</button>
            <button class="fig-chip" onclick="openFigureByNum(128)">fig128</button>
            <button class="fig-chip" onclick="openFigureByNum(139)">fig139</button>
            <button class="fig-chip" onclick="openFigureByNum(142)">fig142</button>
          </div>
        </article>
      </div>
    </section>

    <section id="tab-failures" class="tab-panel">
      <div class="craft-grid">
        {''.join(patterns_html)}
      </div>
    </section>

    <section id="tab-checklists" class="tab-panel">
      <div class="craft-grid">
        <article class="craft-card">
          <h3>Before writing code</h3>
          <ul class="check-list">
            <li><input type="checkbox"><span>Write down the governing equations, asymptotic regimes, and exact landmark identities the script will assert.</span></li>
            <li><input type="checkbox"><span>Choose target journal column width (89 mm single, 120 mm mid, 183 mm double) and one distinct message per panel.</span></li>
            <li><input type="checkbox"><span>Identify where curve families separate widest for direct colour-matched annotations.</span></li>
          </ul>
        </article>
        <article class="craft-card">
          <h3>Before rendering</h3>
          <ul class="check-list">
            <li><input type="checkbox"><span>Load <code>publication.mplstyle</code> (or <code>manuscript.apply()</code> / <code>journal_style.apply()</code>) and seed <code>np.random.default_rng</code>.</span></li>
            <li><input type="checkbox"><span>Include physical units on every axis label and colorbar; use mathtext (<code>$...$</code> at <code>FS_MATH</code>) rather than Arial-missing Unicode sub/superscripts.</span></li>
            <li><input type="checkbox"><span>Compute sloped label rotations from rendered axes geometry and disable minor ticks on nonlinear secondary axes.</span></li>
          </ul>
        </article>
        <article class="craft-card">
          <h3>Inspecting the rendered pixels</h3>
          <ul class="check-list">
            <li><input type="checkbox"><span>Every text label sits off data curves, clear of spines and tick numerals, and completely inside the page canvas.</span></li>
            <li><input type="checkbox"><span>Every leader line has finite length and terminates on the named curve or feature ink.</span></li>
            <li><input type="checkbox"><span>Zoom insets, colorbars, and significance brackets neither clip nor occlude underlying trajectories.</span></li>
          </ul>
        </article>
        <article class="craft-card">
          <h3>Before submission or release</h3>
          <ul class="check-list">
            <li><input type="checkbox"><span>All built-in <code>assert</code> checks pass under <code>python -W error</code> (including <code>assert_aligned</code>, <code>assert_min_font</code>, and <code>assert_in_canvas</code>).</span></li>
            <li><input type="checkbox"><span>Both 600-dpi PNG preview and editable-font (Type 42) vector PDF are generated and figure handles closed via <code>plt.close(fig)</code>.</span></li>
            <li><input type="checkbox"><span>Single-line catalog entry added to <code>figures/README.md</code>; gallery, PDF guide, and web showcase rebuilt cleanly.</span></li>
          </ul>
        </article>
      </div>
    </section>
  </main>

  <div id="modalBackdrop" class="modal-backdrop" onclick="backdropClick(event)">
    <div class="modal" role="dialog" aria-modal="true">
      <div class="modal-head">
        <div>
          <h2 id="modalTitle">Figure</h2>
          <div id="modalMeta" style="font-size:0.8rem;color:var(--ink-muted);margin-top:0.15rem;"></div>
        </div>
        <div class="hero-actions">
          <button class="btn" id="prevBtn" type="button" onclick="stepModal(-1)">&larr; Prev</button>
          <button class="btn" id="nextBtn" type="button" onclick="stepModal(1)">Next &rarr;</button>
          <a class="btn" id="pngLink" href="#" target="_blank" rel="noopener">PNG</a>
          <a class="btn" id="pdfLink" href="#" target="_blank" rel="noopener">Vector PDF</a>
          <a class="btn" id="rawLink" href="#" target="_blank" rel="noopener">Raw .py</a>
          <button class="btn btn-primary" type="button" onclick="closeModal()">Close</button>
        </div>
      </div>
      <div class="modal-body">
        <div id="modalPreviewBox" class="modal-preview">
          <img id="modalImg" src="" alt="">
        </div>
        <p id="modalDesc" style="margin:0;font-size:0.9rem;color:var(--ink-muted);"></p>
        <div id="modalTags" class="chip-row" style="margin-top:0;"></div>
        <div class="code-panel">
          <div class="code-bar">
            <span id="codeFilename">script.py</span>
            <button class="btn" style="padding:0.22rem 0.6rem;font-size:0.76rem;" type="button" id="copyBtn" onclick="copyCode()">Copy Python Code</button>
          </div>
          <pre class="code-view"><code id="codeContent">Loading script...</code></pre>
        </div>
      </div>
    </div>
  </div>

  <footer>
    <div class="wrap">
      <strong>Two Hundred Publication-Quality Figures</strong> (v3.1.0) &middot;
      Yanwei Wang, School of Engineering, Nazarbayev University &middot;
      Code licensed under <a href="https://github.com/ktwyw/publication-figures/blob/main/LICENSE">MIT</a>,
      figures and companion guide under <a href="https://github.com/ktwyw/publication-figures/blob/main/LICENSE-FIGURES.md">CC BY 4.0</a>.
    </div>
  </footer>

  <script>
    const FIGURES = {json.dumps(records, ensure_ascii=False)};
    const SECTIONS = {json.dumps(sections_payload, ensure_ascii=False)};

    let activeSec = "";
    let activeDomain = "";
    let query = "";
    let filtered = FIGURES.slice();
    let currentModalIdx = -1;
    let currentCodeText = "";
    const codeCache = {{}};

    function init() {{
      const savedTheme = localStorage.getItem("pf_theme");
      if (savedTheme === "dark") {{
        document.documentElement.setAttribute("data-theme", "dark");
        document.getElementById("themeBtn").textContent = "Light Mode";
      }}

      // Populate domain dropdown
      const domains = Array.from(new Set(FIGURES.map(f => f.domain))).sort();
      const sel = document.getElementById("domainSelect");
      for (const d of domains) {{
        const count = FIGURES.filter(f => f.domain === d).length;
        const opt = document.createElement("option");
        opt.value = d;
        opt.textContent = `${{d}} (${{count}})`;
        sel.appendChild(opt);
      }}
      sel.addEventListener("change", e => {{
        activeDomain = e.target.value;
        applyFilters();
      }});

      // Populate section pills
      const pills = document.getElementById("sectionPills");
      const allBtn = document.createElement("button");
      allBtn.className = "pill active";
      allBtn.dataset.sec = "";
      allBtn.textContent = `All (${{FIGURES.length}})`;
      allBtn.onclick = () => setSection("");
      pills.appendChild(allBtn);

      for (const s of SECTIONS) {{
        const b = document.createElement("button");
        b.className = "pill";
        b.dataset.sec = s.code;
        b.title = `${{s.title}} (figs. ${{s.range}})`;
        b.textContent = `${{s.code}}: ${{s.title}} (${{s.count}})`;
        b.onclick = () => setSection(s.code);
        pills.appendChild(b);
      }}

      document.getElementById("searchBox").addEventListener("input", e => {{
        query = e.target.value.trim().toLowerCase();
        applyFilters();
      }});

      document.addEventListener("keydown", e => {{
        const modalOpen = document.getElementById("modalBackdrop").classList.contains("open");
        if (e.key === "/" && !modalOpen && document.activeElement.tagName !== "INPUT") {{
          e.preventDefault();
          document.getElementById("searchBox").focus();
        }} else if (modalOpen && e.key === "Escape") {{
          closeModal();
        }} else if (modalOpen && e.key === "ArrowLeft" && currentModalIdx > 0) {{
          stepModal(-1);
        }} else if (modalOpen && e.key === "ArrowRight" && currentModalIdx >= 0 && currentModalIdx < filtered.length - 1) {{
          stepModal(1);
        }}
      }});

      applyFilters();
    }}

    function toggleTheme() {{
      const isDark = document.documentElement.getAttribute("data-theme") === "dark";
      if (isDark) {{
        document.documentElement.removeAttribute("data-theme");
        localStorage.setItem("pf_theme", "light");
        document.getElementById("themeBtn").textContent = "Dark Mode";
      }} else {{
        document.documentElement.setAttribute("data-theme", "dark");
        localStorage.setItem("pf_theme", "dark");
        document.getElementById("themeBtn").textContent = "Light Mode";
      }}
    }}

    function switchTab(name) {{
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
      document.querySelectorAll(".tab-panel").forEach(p => p.classList.toggle("active", p.id === `tab-${{name}}`));
    }}

    function setSection(code) {{
      activeSec = code;
      document.querySelectorAll("#sectionPills .pill").forEach(b => b.classList.toggle("active", b.dataset.sec === code));
      applyFilters();
    }}

    function resetFilters() {{
      activeSec = "";
      activeDomain = "";
      query = "";
      document.getElementById("searchBox").value = "";
      document.getElementById("domainSelect").value = "";
      setSection("");
    }}

    function applyFilters() {{
      filtered = FIGURES.filter(f => {{
        if (activeSec && f.sec !== activeSec) return false;
        if (activeDomain && f.domain !== activeDomain) return false;
        if (query) {{
          const hay = `${{f.id}} ${{f.num}} ${{f.stem}} ${{f.title}} ${{f.desc}} ${{f.domain}} ${{f.secTitle}} ${{f.tags.join(" ")}}`.toLowerCase();
          return query.split(/\\s+/).every(tok => hay.includes(tok));
        }}
        return true;
      }});
      document.getElementById("countLabel").textContent = `Showing ${{filtered.length}} of ${{FIGURES.length}} figures`;
      renderGrid();
    }}

    function renderGrid() {{
      const grid = document.getElementById("cardGrid");
      grid.innerHTML = "";
      const frag = document.createDocumentFragment();
      filtered.forEach((f, idx) => {{
        const card = document.createElement("article");
        card.className = "card";
        card.onclick = () => openModalAt(idx);
        card.innerHTML = `
          <div class="thumb-box">
            <img src="${{f.thumb}}" alt="${{f.stem}}" loading="lazy">
          </div>
          <div class="card-body">
            <div class="card-meta">
              <span>${{f.id.toUpperCase()}} &middot; Sec ${{f.sec}}</span>
              <span class="badge">${{f.domain}}</span>
            </div>
            <h3 class="card-title">${{f.num}}. ${{escapeHtml(f.title)}}</h3>
            <p class="card-desc">${{escapeHtml(f.desc)}}</p>
          </div>
        `;
        frag.appendChild(card);
      }});
      grid.appendChild(frag);
    }}

    function escapeHtml(s) {{
      return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    }}

    async function loadCode(url, filename) {{
      document.getElementById("codeFilename").textContent = filename;
      document.getElementById("copyBtn").textContent = "Copy Code";
      if (codeCache[url]) {{
        currentCodeText = codeCache[url];
        document.getElementById("codeContent").textContent = currentCodeText;
        return;
      }}
      document.getElementById("codeContent").textContent = "Loading source...";
      try {{
        const resp = await fetch(url);
        const txt = await resp.text();
        codeCache[url] = txt;
        currentCodeText = txt;
        document.getElementById("codeContent").textContent = txt;
      }} catch (err) {{
        document.getElementById("codeContent").textContent = `Could not load ${{url}}`;
      }}
    }}

    function openModalAt(idx) {{
      currentModalIdx = idx;
      const f = filtered[idx];
      document.getElementById("modalTitle").textContent = `${{f.num}}. ${{f.title}} (${{f.stem}}.py)`;
      document.getElementById("modalMeta").textContent = `Section ${{f.sec}} (${{f.secTitle}}) · ${{f.domain}}`;
      document.getElementById("modalPreviewBox").style.display = "flex";
      const img = document.getElementById("modalImg");
      img.src = f.img;
      img.alt = f.stem;
      document.getElementById("modalDesc").textContent = f.desc;

      const tagsEl = document.getElementById("modalTags");
      tagsEl.innerHTML = f.tags.map(t => `<span class="badge">${{escapeHtml(t)}}</span>`).join("");

      const pngLink = document.getElementById("pngLink");
      pngLink.href = f.img;
      pngLink.style.display = "inline-flex";

      const pdfLink = document.getElementById("pdfLink");
      if (f.pdf) {{
        pdfLink.href = f.pdf;
        pdfLink.style.display = "inline-flex";
      }} else {{
        pdfLink.style.display = "none";
      }}

      const rawLink = document.getElementById("rawLink");
      rawLink.href = f.code;
      rawLink.textContent = "Raw .py";

      document.getElementById("prevBtn").style.display = "inline-flex";
      document.getElementById("nextBtn").style.display = "inline-flex";
      document.getElementById("prevBtn").disabled = idx <= 0;
      document.getElementById("nextBtn").disabled = idx >= filtered.length - 1;

      loadCode(f.code, `figures/${{f.stem}}.py`);
      document.getElementById("modalBackdrop").classList.add("open");
    }}

    function openFigureByNum(num) {{
      resetFilters();
      switchTab("gallery");
      const idx = filtered.findIndex(f => f.num === num);
      if (idx >= 0) openModalAt(idx);
    }}

    function openSharedCode(filename) {{
      currentModalIdx = -1;
      document.getElementById("modalTitle").textContent = `Shared Module: figures/${{filename}}`;
      document.getElementById("modalMeta").textContent = "Shared style sheet / layout helper module";
      document.getElementById("modalPreviewBox").style.display = "none";
      document.getElementById("modalDesc").textContent = `Shared infrastructure loaded by figure scripts in figures/.`;
      document.getElementById("modalTags").innerHTML = "";
      document.getElementById("pngLink").style.display = "none";
      document.getElementById("pdfLink").style.display = "none";
      document.getElementById("prevBtn").style.display = "none";
      document.getElementById("nextBtn").style.display = "none";
      const rawLink = document.getElementById("rawLink");
      rawLink.href = `code/${{filename}}`;
      rawLink.textContent = "Raw file";
      loadCode(`code/${{filename}}`, `figures/${{filename}}`);
      document.getElementById("modalBackdrop").classList.add("open");
    }}

    function stepModal(delta) {{
      const next = currentModalIdx + delta;
      if (next >= 0 && next < filtered.length) openModalAt(next);
    }}

    function closeModal() {{
      document.getElementById("modalBackdrop").classList.remove("open");
    }}

    function backdropClick(e) {{
      if (e.target.id === "modalBackdrop") closeModal();
    }}

    async function copyCode() {{
      if (!currentCodeText) return;
      await navigator.clipboard.writeText(currentCodeText);
      document.getElementById("copyBtn").textContent = "Copied";
      setTimeout(() => {{ document.getElementById("copyBtn").textContent = "Copy Code"; }}, 1600);
    }}

    init();
  </script>
</body>
</html>
"""
    (SITEDIR / "index.html").write_text(index_html, encoding="utf-8")
    print(
        f"Built _site/: {len(records)} figures, {highres_count} high-res PNGs, "
        f"{pdf_count} vector PDFs, interactive index.html"
    )


if __name__ == "__main__":
    sys.exit(build() or 0)
