# Contributing

Contributions that add well-crafted, equation-derived figure types or improve numerical, statistical, or typographic precision are welcome.

## House Contract for Every Script

Every figure script in `figures/figNNN_slug.py` follows seven invariants enforced by `tools/verify_all.py` and `pytest`:

1. **Standalone execution:** Runs directly via `python figures/figNNN_slug.py` using only `numpy`, `scipy`, `matplotlib`, and (optionally) the shared helpers in `figures/` (`publication.mplstyle`, `journal_style.py`, `ashby.py`, `manuscript.py`).
2. **Derive, never sketch:** Every curve, contour, envelope, and phase boundary is computed from governing equations or statistical estimators.
3. **Deterministic RNG:** Every random draw uses a seeded `np.random.default_rng(...)` (never legacy `np.random.seed`).
4. **Falsifiable built-in self-check:** Every script asserts at least one non-trivial mathematical, physical, or statistical landmark via `assert` and prints a short confirmation line.
5. **Cross-platform typography:** Avoid raw Unicode sub/superscripts (`U+2070`--`U+209F`), `\u2609`, `\u221d`, and `\u27e8`--`\u27e9` in strings rendered by `Arial` or `Helvetica`; use Matplotlib mathtext (`$...$`) instead, set at `ms.FS_MATH` (`7.2 pt`) in `manuscript.py` figures so sub/superscripts stay above `5.0 pt`.
6. **Exact-size manuscript checks (`fig101+`):** Figures built on `figures/manuscript.py` call `ms.assert_min_font(fig)`, `ms.assert_in_canvas(fig)`, and (for multi-panel grids) `ms.assert_aligned(...)`.
7. **Clean twin outputs & resource cleanup:** Saves both 600-dpi `.png` and vector `.pdf` and closes the figure via `plt.close(fig)`.

## Adding a New Figure

See [`docs/ADDING_FIGURES.md`](docs/ADDING_FIGURES.md) for the step-by-step scaffolding workflow (`python tools/new_figure.py 201 slug "One-line description"`).

## Running Verification Locally

```bash
pip install -e ".[dev]"
python tools/verify_all.py --render
pytest
python tools/make_gallery.py
python tools/build_site.py
```

If a local TeX distribution (`pdflatex`) is installed, rebuild the illustrated PDF guide with:

```bash
python figures/build_guide.py
```

## Licensing

By contributing code or figures, you agree that contributed Python code is licensed under [MIT](LICENSE) and rendered figures/documentation under [CC BY 4.0](LICENSE-FIGURES.md).
