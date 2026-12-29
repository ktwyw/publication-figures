"""Cross-platform verification and rendering suite for publication-figures.

Usage:
    python tools/verify_all.py            # static + in-memory execution under -W error
    python tools/verify_all.py --render   # render all 200 PNG+PDF files + verify all checks
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import re
import runpy
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIGDIR = ROOT / "figures"
GALDIR = ROOT / "gallery"

# Unicode codepoints missing from Arial/Helvetica on Windows and macOS
ARIAL_FORBIDDEN = set(
    [chr(c) for c in range(0x2070, 0x20A0)]  # Unicode super/subscripts ⁰..ₜ (excl. ¹²³ in Latin-1)
    + ["\u2609", "\u221d", "\u27e8", "\u27e9"]
)

CATALOG_PAT = re.compile(r"^- `(fig(\d{3})_[a-z0-9_]+)\.py` \u2014 (.+)$")


def parse_catalog() -> list[tuple[int, str, str]]:
    readme = (FIGDIR / "README.md").read_text(encoding="utf-8")
    entries = []
    for line in readme.splitlines():
        m = CATALOG_PAT.match(line)
        if m:
            entries.append((int(m.group(2)), m.group(1), m.group(3)))
    entries.sort()
    return entries


def check_catalog_and_metadata(entries: list[tuple[int, str, str]]) -> list[str]:
    errors: list[str] = []
    scripts = sorted(FIGDIR.glob("fig[0-9][0-9][0-9]_*.py"))
    if len(entries) < 200:
        errors.append(f"Expected >= 200 catalog entries in figures/README.md, got {len(entries)}")
    if len(scripts) != len(entries):
        errors.append(
            f"Script count ({len(scripts)}) != catalog count ({len(entries)})"
        )
    cat_stems = [stem for _, stem, _ in entries]
    disk_stems = [p.stem for p in scripts]
    if cat_stems != disk_stems:
        missing_in_cat = set(disk_stems) - set(cat_stems)
        missing_on_disk = set(cat_stems) - set(disk_stems)
        errors.append(
            f"Catalog/script mismatch: missing_in_cat={sorted(missing_in_cat)}, "
            f"missing_on_disk={sorted(missing_on_disk)}"
        )

    nums = [num for num, _, _ in entries]
    expected_nums = list(range(1, len(entries) + 1))
    if nums != expected_nums:
        errors.append("Figure numbers are not contiguous 1..N")

    # Verify CITATION.cff and pyproject.toml metadata invariants
    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    for needle in (
        "School of Engineering, Nazarbayev University, Astana, Kazakhstan",
        "0000-0002-8488-9833",
        "wangyanwei@gmail.com",
        "MIT",
        "CC-BY-4.0",
    ):
        if needle not in cff:
            errors.append(f"CITATION.cff missing required metadata: {needle!r}")
    if "Digital Sciences" in cff:
        errors.append("CITATION.cff contains outdated affiliation 'Digital Sciences'")

    pyproj = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if 'version = "3.1.0"' not in pyproj or "version: 3.1.0" not in cff:
        errors.append("Version mismatch between pyproject.toml and CITATION.cff")

    guide_pdf = FIGDIR / "figure_guide.pdf"
    if not guide_pdf.exists() or guide_pdf.stat().st_size < 100_000:
        errors.append("figures/figure_guide.pdf is missing or unexpectedly small")

    return errors


def check_ast_contracts(scripts: list[Path]) -> list[str]:
    errors: list[str] = []
    for path in scripts:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        doc = ast.get_docstring(tree) or ""
        if not doc.strip():
            errors.append(f"{path.name}: missing module docstring")
        # Allow mathematical factorial notation such as n! or (n - 1)!
        doc_no_fact = re.sub(r"\b[A-Za-z0-9)]\!", "", doc)
        if "!" in doc_no_fact:
            errors.append(f"{path.name}: exclamation mark in module docstring")

        asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        if not asserts:
            errors.append(f"{path.name}: missing built-in assert self-check")
        for a in asserts:
            if isinstance(a.test, ast.Constant) and a.test.value is True:
                errors.append(f"{path.name}: trivial 'assert True' is forbidden")

        has_close = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute) and func.attr == "close":
                    has_close = True
                if (
                    isinstance(func, ast.Attribute)
                    and func.attr == "seed"
                    and isinstance(func.value, ast.Attribute)
                    and func.value.attr == "random"
                ):
                    errors.append(f"{path.name}: uses legacy np.random.seed instead of default_rng")
        if not has_close:
            errors.append(f"{path.name}: missing plt.close(fig)")

        num = int(path.name[3:6])
        if num >= 101 and "assert_in_canvas" not in src:
            errors.append(f"{path.name}: manuscript figure missing ms.assert_in_canvas(fig)")
        if num >= 101 and "assert_min_font" not in src:
            errors.append(f"{path.name}: manuscript figure missing ms.assert_min_font(fig)")

        # Check non-docstring, non-print string constants for Arial/Helvetica-missing glyphs
        ignored_str_ids: set[int] = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "print"
            ):
                for sub in ast.walk(node):
                    ignored_str_ids.add(id(sub))
            elif isinstance(
                node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    ignored_str_ids.add(id(node.body[0].value))

        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in ignored_str_ids
            ):
                bad = sorted(ch for ch in set(node.value) if ch in ARIAL_FORBIDDEN)
                if bad:
                    codes = ", ".join(f"U+{ord(c):04X}" for c in bad)
                    errors.append(
                        f"{path.name}:{node.lineno}: Arial-unsupported glyph(s) {codes} in {node.value!r}"
                    )
    return errors


def execute_all_scripts(scripts: list[Path], render: bool) -> list[str]:
    errors: list[str] = []
    if str(FIGDIR) not in sys.path:
        sys.path.insert(0, str(FIGDIR))
    import manuscript as ms

    orig_savefig = plt.Figure.savefig
    captured: list[plt.Figure] = []

    def dry_savefig(self: plt.Figure, *args, **kwargs):
        if self not in captured:
            captured.append(self)
        self.canvas.draw()

    if not render:
        plt.Figure.savefig = dry_savefig  # type: ignore[method-assign]

    try:
        for idx, path in enumerate(scripts, start=1):
            plt.close("all")
            plt.rcdefaults()
            captured.clear()
            buf = io.StringIO()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    with contextlib.redirect_stdout(buf):
                        runpy.run_path(str(path), run_name="__main__")
            except Exception as exc:
                errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
                continue
            finally:
                plt.close("all")

            if render:
                for ext in ("png", "pdf"):
                    out = path.with_suffix(f".{ext}")
                    if not out.exists() or out.stat().st_size == 0:
                        errors.append(f"{path.name}: failed to write {out.name}")

            if idx % 25 == 0 or idx == len(scripts):
                mode = "rendered" if render else "verified"
                print(f"  [{idx:3d}/{len(scripts)}] {mode} cleanly through {path.name}")

        # Second pass on manuscript figures (101..200) forcing DejaVu Sans metrics
        # so cross-OS font width differences never clip text on Linux vs Windows/macOS.
        ms_scripts = [p for p in scripts if int(p.name[3:6]) >= 101]
        orig_apply = ms.apply

        def dejavu_apply():
            orig_apply()
            plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

        plt.Figure.savefig = dry_savefig  # type: ignore[method-assign]
        ms.apply = dejavu_apply  # type: ignore[assignment]
        try:
            for path in ms_scripts:
                plt.close("all")
                captured.clear()
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("error")
                        with contextlib.redirect_stdout(io.StringIO()):
                            runpy.run_path(str(path), run_name="__main__")
                except Exception as exc:
                    errors.append(
                        f"{path.name} [DejaVu Sans metric check]: {type(exc).__name__}: {exc}"
                    )
                finally:
                    plt.close("all")
        finally:
            ms.apply = orig_apply  # type: ignore[assignment]
        print(f"  [DejaVu Sans cross-OS metric check] {len(ms_scripts)} manuscript scripts checked")
    finally:
        plt.Figure.savefig = orig_savefig  # type: ignore[method-assign]
        plt.close("all")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--render",
        action="store_true",
        help="Write all 600-dpi PNG and vector PDF figure files to disk",
    )
    parser.add_argument(
        "--static-only",
        action="store_true",
        help="Run catalog, metadata, and AST contract checks without executing scripts",
    )
    args = parser.parse_args()

    entries = parse_catalog()
    scripts = sorted(FIGDIR.glob("fig[0-9][0-9][0-9]_*.py"))

    print(f"Checking catalog, metadata, and AST contracts across {len(scripts)} scripts...")
    errors = check_catalog_and_metadata(entries)
    errors.extend(check_ast_contracts(scripts))

    if not args.static_only:
        mode = "Rendering and self-checking" if args.render else "Executing and self-checking"
        print(f"{mode} all {len(scripts)} scripts under strict -W error...")
        errors.extend(execute_all_scripts(scripts, render=args.render))

    if errors:
        print(f"\nFAILED with {len(errors)} error(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"\nALL CHECKS PASSED ({len(scripts)} scripts, 0 warnings, 0 contract violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
