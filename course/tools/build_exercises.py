#!/usr/bin/env python3
"""Build the course exercise notebooks from their single-source files.

Each module's exercises live in course/exercises/src/NN_name.py, written in the
"percent" format:

    # %% [markdown]            a markdown cell (lines start with "# ")
    # %% [markdown] solution   markdown that appears only in the solution notebook
    # %% [markdown] starter    markdown that appears only in the starter notebook
    # %%                       a code cell

Inside code cells, a solution region is delimited by

    # BEGIN SOLUTION
    ...solution lines...
    #> starter line            (optional; appears only in the starter)
    # END SOLUTION

In the starter notebook the region becomes its `#>` lines, or, if there are none,
`raise NotImplementedError("your code here")` at the region's indentation.

Outputs:
    course/exercises/NN_name.ipynb             starter notebooks (no outputs)
    course/exercises/solutions/NN_name.ipynb   solution notebooks (no outputs)

Usage:
    .venv/bin/python course/tools/build_exercises.py            # build all
    .venv/bin/python course/tools/build_exercises.py --execute  # build, then run every solution notebook
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

COURSE = Path(__file__).resolve().parents[1]
SRC = COURSE / "exercises" / "src"
OUT = COURSE / "exercises"
SOL = OUT / "solutions"

CELL = re.compile(r"^# %%(?: \[markdown\])?(?: (solution|starter))?\s*$")
KERNEL = {"name": "sales-reinforcer", "display_name": "Python 3 (sales-reinforcer)", "language": "python"}


def split_cells(text: str):
    cells, kind, audience, buf = [], None, None, []
    for line in text.splitlines():
        m = CELL.match(line)
        if m:
            if kind:
                cells.append((kind, audience, buf))
            kind = "markdown" if "[markdown]" in line else "code"
            audience, buf = m.group(1), []
        elif kind:
            buf.append(line)
    if kind:
        cells.append((kind, audience, buf))
    return cells


def markdown_source(lines):
    out = []
    for ln in lines:
        if ln.startswith("# "):
            out.append(ln[2:])
        elif ln.rstrip() == "#":
            out.append("")
        elif not ln.strip():
            continue  # blank separator between cells
        else:
            raise ValueError(f"markdown line must start with '# ': {ln!r}")
    return "\n".join(out).strip("\n")


def code_source(lines, solution: bool) -> str:
    out, inside, indent, starter = [], False, "", []
    for ln in lines:
        s = ln.strip()
        if s == "# BEGIN SOLUTION":
            inside, indent, starter = True, ln[: len(ln) - len(ln.lstrip())], []
            continue
        if s == "# END SOLUTION":
            if not solution:
                out += starter or [f'{indent}raise NotImplementedError("your code here")']
            inside = False
            continue
        if inside:
            if s.startswith("#>"):
                starter.append(indent + s[2:].lstrip(" ") if s != "#>" else "")
            elif solution:
                out.append(ln)
            continue
        out.append(ln)
    if inside:
        raise ValueError("unterminated # BEGIN SOLUTION")
    return "\n".join(out).strip("\n")


def build(path: Path, solution: bool):
    nb = new_notebook()
    nb.metadata["kernelspec"] = KERNEL
    nb.metadata["language_info"] = {"name": "python"}
    for kind, audience, lines in split_cells(path.read_text()):
        if audience == "solution" and not solution or audience == "starter" and solution:
            continue
        if kind == "markdown":
            nb.cells.append(new_markdown_cell(markdown_source(lines)))
        else:
            src = code_source(lines, solution)
            if src.strip():
                nb.cells.append(new_code_cell(src))
    for i, c in enumerate(nb.cells):
        c["id"] = f"{path.stem[:2]}-{i:03d}"
    return nb


def execute(path: Path, save_dir: Path | None = None) -> None:
    from nbclient import NotebookClient
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=900, kernel_name=KERNEL["name"],
                   resources={"metadata": {"path": str(path.parent)}}).execute()
    if save_dir:  # executed copies contain confidential outputs: keep them outside the repo
        save_dir.mkdir(parents=True, exist_ok=True)
        nbformat.write(nb, save_dir / path.name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--execute", action="store_true", help="run each solution notebook (outputs are not saved)")
    ap.add_argument("--save-dir", type=Path, help="with --execute: write executed copies here (outside the repo)")
    ap.add_argument("only", nargs="*", help="module prefixes to build, e.g. 03 07")
    args = ap.parse_args()
    SOL.mkdir(parents=True, exist_ok=True)
    sources = sorted(p for p in SRC.glob("[0-9][0-9]_*.py") if not args.only or p.name[:2] in args.only)
    failed = []
    for src in sources:
        for solution, folder in ((False, OUT), (True, SOL)):
            nbformat.write(build(src, solution), folder / f"{src.stem}.ipynb")
        print(f"built {src.stem}", flush=True)
        if args.execute:
            try:
                execute(SOL / f"{src.stem}.ipynb", args.save_dir)
                print(f"  solution runs cleanly", flush=True)
            except Exception as e:  # noqa: BLE001
                failed.append(src.stem)
                print(f"  FAILED: {str(e)[-1500:]}", flush=True)
    if failed:
        sys.exit(f"solution notebooks failed: {failed}")


if __name__ == "__main__":
    main()
