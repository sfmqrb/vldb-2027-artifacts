"""Draws all figures and writes numbers.txt, which holds what the scripts print.

    python plots/redraw.py                                           from results/ to my_figures/
    python plots/redraw.py --results my_results --out my_figures     from the measurements of a run
    python plots/redraw.py --extended                                also Figures 2 and 6 with all datasets

It needs only Python with numpy, pandas and matplotlib, on any system.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# script, and what it draws or prints
PLOTS = [
    ("fig02_fixed_setup", "Figure 2"),
    ("fig03_fixed_recall", "Figure 3"),
    ("fig04_billion", "Figure 4"),
    ("fits", "Fits of the power law and the poly-logarithm"),
    ("phases", "Share of the exploration phase in the cost"),
    ("fig06_explore_box", "Figure 6"),
    ("fig07_lid", "Figure 7, and the LID column of Table 2"),
    ("lid_correlation", "Correlation between the growth of LID and of the cost"),
]
# --extended: the figures that the paper draws for three datasets, with all datasets
EXTENDED = [
    ("fig02_fixed_setup", "Figure 2 with all datasets"),
    ("fig06_explore_box", "Figure 6 with all datasets"),
]


def remove_earlier(out):
    """Removes the figures of an earlier run, so that the folder holds only those of this run."""
    for folder in (out, out / "full"):
        for script, _ in PLOTS + EXTENDED:
            for suffix in (".pdf", ".png"):
                (folder / (script + suffix)).unlink(missing_ok=True)
    if (out / "full").is_dir() and not any((out / "full").iterdir()):
        (out / "full").rmdir()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, default=ROOT / "my_figures")
    ap.add_argument("--extended", action="store_true",
                    help="also Figures 2 and 6 with all datasets, into the subfolder full/, and a PNG of every figure")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    remove_earlier(args.out)

    numbers = ""
    plots = [(*plot, []) for plot in PLOTS]
    if args.extended:
        plots = [(*plot, ["--png"]) for plot in PLOTS] + [(*plot, ["--png", "--all-datasets"]) for plot in EXTENDED]
    for script, title, options in plots:
        # what a script prints goes to numbers.txt; its warnings and errors go to the screen only
        run = subprocess.run([sys.executable, str(HERE / f"{script}.py"), "--results", str(args.results),
                              "--out", str(args.out), *options], stdout=subprocess.PIPE, text=True)
        if run.returncode:
            print(run.stdout)
            sys.exit(f"failed: plots/{script}.py")
        lines = run.stdout.splitlines()
        notes = [line for line in lines if line.startswith(("wrote ", "skipped: "))]
        printed = "\n".join(line for line in lines if line not in notes).strip("\n")
        print(f"    {title}: " + " ".join(note.replace(str(ROOT) + os.sep, "") for note in notes), flush=True)
        if printed:
            print("\n".join("        " + line for line in printed.splitlines()), flush=True)
            numbers += f"{title} (plots/{script}.py)\n{printed}\n\n"
    with open(args.out / "numbers.txt", "w", newline="\n") as f:
        f.write(numbers)

    sys.path.insert(0, str(HERE))
    import common
    used = next(font for font in common.SERIF if common.has_font(font))
    if used != common.SERIF[0]:
        print(f"    {common.SERIF[0]} is not installed: the text is set in {used}")
    if not common.has_font(common.SMALL_CAPS):
        print(f"    {common.SMALL_CAPS} is not installed: no small capitals")


if __name__ == "__main__":
    main()
