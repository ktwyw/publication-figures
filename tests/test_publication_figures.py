"""Pytest suite verifying catalog, shared modules, AST contracts, and script execution."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FIGDIR = ROOT / "figures"
TOOLSDIR = ROOT / "tools"

for p in (str(FIGDIR), str(TOOLSDIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ashby  # noqa: E402
import journal_style as js  # noqa: E402
import manuscript as ms  # noqa: E402
import verify_all  # noqa: E402


def test_catalog_and_metadata_sync():
    entries = verify_all.parse_catalog()
    assert len(entries) >= 200
    errors = verify_all.check_catalog_and_metadata(entries)
    assert errors == [], "\n".join(errors)


def test_gallery_thumbnails_and_contact_sheets_exist():
    entries = verify_all.parse_catalog()
    for _, stem, _ in entries:
        thumb = ROOT / "gallery" / "thumbs" / f"{stem}.png"
        assert thumb.exists() and thumb.stat().st_size > 500, f"missing thumbnail {thumb}"
    n_sheets = (len(entries) + 24) // 25
    for idx in range(1, n_sheets + 1):
        sheet = ROOT / "gallery" / f"sheet{idx}.png"
        assert sheet.exists() and sheet.stat().st_size > 10_000, f"missing contact sheet {sheet}"


def test_all_scripts_ast_and_glyph_contracts():
    scripts = sorted(FIGDIR.glob("fig[0-9][0-9][0-9]_*.py"))
    assert len(scripts) >= 200
    errors = verify_all.check_ast_contracts(scripts)
    assert errors == [], "\n".join(errors)


def test_manuscript_module_guards():
    ms.apply()
    fig = ms.figure(ms.SINGLE, 55.0)
    gs = ms.grid(fig, 1, 2, left=12, right=4, top=6, bottom=10, wspace=12)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    x = np.linspace(0.0, 1.0, 20)
    ax_a.plot(x, x**2)
    ax_b.plot(x, np.sqrt(x))
    ms.panel_label(ax_a, "a")
    ms.panel_label(ax_b, "b")
    assert ms.assert_aligned([ax_a, ax_b]) <= 1.5
    assert ms.assert_min_font(fig) >= 5.0
    assert ms.assert_in_canvas(fig) <= 0.5

    # Verify assert_in_canvas catches a deliberately clipped annotation
    bad = ax_b.text(1.35, 0.5, "clipped right label", transform=ax_b.transAxes)
    with pytest.raises(AssertionError, match="overflows canvas"):
        ms.assert_in_canvas(fig)
    bad.remove()

    # Verify assert_min_font catches sub-5-pt text
    tiny = ax_a.text(0.5, 0.5, "tiny", fontsize=4.2)
    with pytest.raises(AssertionError, match="below 5 pt"):
        ms.assert_min_font(fig)
    tiny.remove()
    plt.close(fig)


def test_journal_style_negative_and_positive_slope_triangle():
    js.apply()
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-1, 1e2)
    ax.set_ylim(1e-2, 1e1)
    js.slope_triangle(ax, 1.0, 1.0, 0.5, -1.0, "C0", "1", "1")
    js.slope_triangle(ax, 0.3, 0.05, 0.5, 2.0, "C1", "2", "1")
    # For negative slope, run label sits above y0=1.0; for positive slope, below y0=0.05
    texts = {t.get_color(): t for t in ax.texts if t.get_text() == "1" and t.get_ha() == "center"}
    assert texts["C0"].get_position()[1] > 1.0
    assert texts["C1"].get_position()[1] < 0.05
    plt.close(fig)


def test_ashby_yellow_contrast_and_default_guideline_label():
    ms.apply()
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ashby.setup(ax, (1e2, 1e4), (1e-1, 1e3), "Density", "Modulus")
    ashby.bubble(ax, 3.4, 2.2, 0.3, 0.6, 35, "#F0E442", "Ceramics")
    ashby.guideline(ax, 1.0, 1e3, 10.0, label="$E/\\rho$")
    cer_text = [t for t in ax.texts if t.get_text() == "Ceramics"][0]
    assert cer_text.get_color().upper() == "#8A6D00"
    plt.close(fig)


def test_all_200_scripts_execute_without_warnings():
    scripts = sorted(FIGDIR.glob("fig[0-9][0-9][0-9]_*.py"))
    errors = verify_all.execute_all_scripts(scripts, render=False)
    assert errors == [], "\n".join(errors)
