"""Render the approved Figure 10 from its verified saved values."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import StrMethodFormatter

PANELS = (
    ("Coal procurement", "all_activity_coal", "Delta_cap_coal", "Paired difference (FU per step)", "FU/step"),
    ("Population", "population_all", "Interaction", "Interaction (population units)", "population units"),
    ("Farmland cells", "farm", "Interaction", "Interaction (cells)", "cells"),
    ("Total fuel procurement", "all_activity_fuel", "Interaction", "Interaction (FU per step)", "FU/step"),
)
IDS = ("01", "03", "06", "07", "09", "12")
PARAMETERS = {
    "pcf": ("fuel_needs_pc", ("2.5", "4.0", "0.5", "1.5", "3.0", "2.0")),
    "cr": ("cultivable_rate", ("0.9", "1.0", "0.1", "0.5", "0.8", "0.7")),
    "exc": ("ex_cost_Coal", ("0.02", "0.01", "0.04", "0.06", "0.05", "0.08")),
}
def plot(out, rows):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                         "axes.linewidth": .65, "axes.unicode_minus": False})
    fig, axes = plt.subplots(2, 2, figsize=(394.35522 / 72.27, 4.85))
    fig.subplots_adjust(left=.13, right=.975, bottom=.10, top=.93, wspace=.48, hspace=.64)
    for letter, (title, _, _, ylabel, _), ax in zip("abcd", PANELS, axes.flat):
        panel = [row for row in rows if row["panel"] == letter]
        ax.set_title(f"({letter})  {title}", loc="left", fontweight="bold", fontsize=9, pad=8)
        ax.grid(axis="y", color="#dddddd", linewidth=.6)
        ax.set_axisbelow(True)
        ax.axhline(0, color="#555555", linestyle="--", linewidth=.8)
        for position, row in enumerate(panel):
            center, low, high = (row[key] for key in ("mean", "ci_low", "ci_high"))
            ax.errorbar(position, center, yerr=[[center-low], [high-center]], fmt="o", markersize=3.4,
                        color="#223b45", markerfacecolor="#80b4c3" if row["ci_excludes_zero"] else "white",
                        elinewidth=.9, capsize=2.6, zorder=3)
        ax.set(xticks=range(6), xticklabels=[r["condition"].split("_")[1] for r in panel],
               xlabel="Condition (food ID)", ylabel=ylabel, xlim=(-.48, 5.48))
        ceiling = max(r["ci_high"] for r in panel)
        ax.set_ylim(-.08 * ceiling, 1.1 * ceiling)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.spines[["top", "right"]].set_visible(False)
    for extension in ("pdf", "png"):
        metadata = {"CreationDate": None, "ModDate": None} if extension == "pdf" else None
        fig.savefig(out / f"Figure10_candidate.{extension}", dpi=400, facecolor="white", metadata=metadata)
    plt.close(fig)


def render(rows, output):
    original_close = plt.close
    original_save = plt.Figure.savefig
    fig = None

    def retain_plot(figure, *args, **kwargs):
        nonlocal fig
        fig = figure

    # Reuse the approved plot function and exact points. Intercept output to
    # add the shared table without changing the physical size of the panels.
    from unittest.mock import patch
    with patch.object(plt.Figure, "savefig", retain_plot), patch.object(plt, "close"):
        plot(output, rows)
    assert fig is not None, "Figure missing"
    width, height = fig.get_size_inches()
    extra = .93
    scale = height/(height+extra)
    shift = 1-scale
    fig.set_size_inches(width, height+extra)
    fig.subplots_adjust(bottom=shift+.10*scale, top=shift+.93*scale)
    for ax in fig.axes:
        assert ax.get_xlabel() == "Condition (food ID)"
        ax.set_xlabel("Parameter combination")
    table = fig.add_axes([.13, .026, .845, .133], frameon=False)
    table.set_axis_off()
    grid = table.table(cellText=[[k, *v[1]] for k,v in PARAMETERS.items()],
                       colLabels=["Condition", *IDS], cellLoc="center",
                       colWidths=[.22]+[.13]*6, bbox=[0,0,1,1])
    grid.auto_set_font_size(False)
    grid.set_fontsize(8)
    for (row, column), cell in grid.get_celld().items():
        cell.set_edgecolor("#b5b5b5")
        cell.set_linewidth(.4)
        if row == 0 or column == 0:
            cell.set_facecolor("#f0f0f0")
            cell.set_text_props(weight="bold")
    original_save(fig, output/"Figure10_after.pdf", facecolor="white",
                  metadata={"CreationDate": None, "ModDate": None})
    original_save(fig, output/"Figure10_after.png", dpi=400, facecolor="white")
    original_close(fig)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir()
    with Path(__file__).with_name("condition_and_contrast_verification.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["condition"] = "food_" + row["condition"]
        row["ci_excludes_zero"] = row["marker"] == "filled"
        for key in ("mean", "ci_low", "ci_high"):
            row[key] = float(row[key])
    ordered = sorted(rows, key=lambda row: (row["panel"], row["condition"]))
    assert [(row["panel"], row["condition"]) for row in ordered] == [
        (letter, f"food_{condition}") for letter in "abcd" for condition in IDS
    ]
    render(ordered, output)
