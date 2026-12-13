"""F7-003 figure generation from the audited summaries."""
import argparse
import io
import hashlib
import json
import platform
from pathlib import Path

import contourpy
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import __version__ as scipy_version
from scipy.interpolate import RegularGridInterpolator

HERE = Path(__file__).resolve().parent
KEY = ["pcf", "cr", "exc"]
P = np.arange(1, 11) / 2
Y = np.arange(1, 11) / 10
X = np.arange(1, 11) / 100
BODY = (80, 60, 40, 20)
SUPP = (50, 10)
GRID = pd.MultiIndex.from_product([P, Y, X], names=KEY)
INPUTS = ("figure7_replicate_summary.csv", "figure7_condition_summary.csv")
STATS = (
    "input_hashes.csv", "condition_uncertainty_summary.csv", "legacy_comparison_conditions.csv",
    "contour_uncertainty_summary.csv", "contour_edge_crossing.csv",
    "contour_topology.csv", "contour_bootstrap_panel_draws.csv",
)
COLORS_A = LinearSegmentedColormap.from_list("legacy", ["blue", "purple", "red"])(np.linspace(0, 1, 10))
COLORS_B = ("#21304A", "#24538A", "#006768", "#633A71", "#98440E",
            "#225675", "#66323C", "#654906", "#2C5A32", "#242424")
DASHES = ("solid", (0, (1, 1.2)), (0, (3, 1.5)), (0, (5, 2)),
          (0, (3, 1, 1, 1)), (0, (6, 1, 1, 1)), (0, (2, 1, 2, 2.5)),
          (0, (7, 1.5, 2, 1.5)), (0, (4, 1, 1, 1, 1, 1)), (0, (5, 2, 1, 2, 1, 2)))
WIDTH_MM = 138.6
DPI = 600
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "F7-003",
                     "xtick.direction": "out", "ytick.direction": "out",
                     "path.simplify": False, "lines.scale_dashes": False})


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def keyed(frame, index=GRID):
    ordered = frame.set_index(index.names).sort_index()
    check(ordered.index.equals(index), "Unexpected, missing or duplicate grid keys")
    return ordered


def load_audited_data(root):
    base = root / "figure7_data_integration"
    stats = root / "figure7_statistical_analysis"
    hashes = {name: sha(base / name) for name in INPUTS}
    old_hashes = pd.read_csv(stats / STATS[0]).set_index("file").sha256
    f7001_hashes = dict(line.split()[::-1] for line in (base / "SHA256SUMS.txt").read_text().splitlines() if line.strip())
    for name, digest in hashes.items():
        check(digest == old_hashes[name] == f7001_hashes[name], f"F7-001/F7-002 input hash mismatch: {name}")

    cols = KEY + ["seed", "condition_id", "model_version", "data_rows", "late_rows",
                  "valid_share_steps", "coal_share_late_mean", "stored_ratio_mean_late"]
    runs = pd.read_csv(base / INPUTS[0], usecols=cols, float_precision="round_trip")
    expected = pd.MultiIndex.from_product([P, Y, X, range(1, 101)], names=KEY + ["seed"])
    runs = keyed(runs, expected)
    check(len(runs) == 100000 and (runs.model_version == "v0.2").all(), "Unexpected run count or version")
    check((runs.data_rows == 801).all() and (runs.late_rows == 200).all(), "Unexpected time coverage")
    check((runs.valid_share_steps == 200).all(), "Incomplete late-window fuel shares")
    values = runs.coal_share_late_mean.to_numpy().reshape(1000, 100)
    check(np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all(), "Invalid coal share")
    np.testing.assert_allclose(runs.coal_share_late_mean, runs.stored_ratio_mean_late, rtol=0, atol=1e-14)
    condition = keyed(pd.read_csv(base / INPUTS[1], float_precision="round_trip"))
    for field in ("expected_replicates", "actual_replicates", "structurally_valid_replicates", "valid_replicates"):
        check((condition[field] == 100).all(), f"Incorrect {field}")
    check((condition.model_version == "v0.2").all(), "Condition model version")
    check(np.array_equal(runs.condition_id.to_numpy().reshape(1000, 100),
                         np.repeat(condition.condition_id.to_numpy()[:, None], 100, axis=1)), "Condition ID mismatch")
    mean = values.mean(axis=1)
    mean20 = values[:, :20].mean(axis=1)
    np.testing.assert_allclose(mean, condition.coal_share_mean, atol=1e-14, rtol=0)
    u = keyed(pd.read_csv(stats / STATS[1]))
    legacy = keyed(pd.read_csv(stats / STATS[2]))
    for independently, saved in ((mean, u.mean_pp), (mean, legacy.n100_pp), (mean20, legacy.n20_pp)):
        np.testing.assert_allclose(independently * 100, saved, atol=1e-10, rtol=0)
    half = u.t_halfwidth_pp
    check(np.isfinite(u[["t_lower_pp", "t_upper_pp", "t_halfwidth_pp"]]).all().all(), "Invalid intervals")
    check(round(half.median(), 3) == .226 and round(half.max(), 3) == 1.573 and (half <= 1).sum() == 873,
          "F7-002 precision mismatch")
    t = pd.read_csv(stats / STATS[3])
    abs_delta = abs(mean - mean20) * 100
    check(round(abs_delta.mean(), 3) == .276 and round(abs_delta.max(), 3) == 2.268, "Prefix difference mismatch")
    plot = condition[["condition_id"]].assign(mean100_pp=mean * 100, mean20_pp=mean20 * 100,
        t_lower_pp=u.t_lower_pp, t_upper_pp=u.t_upper_pp, t_halfwidth_pp=half, mcse_pp=u.mcse_pp)
    summary = {"replicate_rows": len(runs), "condition_rows": len(condition),
               "replicate_share_range": [values.min(), values.max()],
               "max_condition_mean_abs_diff_ratio": abs(mean - condition.coal_share_mean).max(),
               "prefix_mae_pp": abs_delta.mean(), "prefix_max_pp": abs_delta.max(),
               "median_halfwidth_pp": half.median(), "max_halfwidth_pp": half.max(), "halfwidth_le_1": 873}
    for level, count, disagreements, uncertain in [(10, 442, 2, 6), (50, 270, 1, 9)]:
        ref = keyed(t[t.threshold_pp == level])
        np.testing.assert_allclose(plot.mean100_pp, ref.mean_pp, atol=1e-10, rtol=0)
        bounds_class = np.where(u.t_upper_pp < level, "below",
                                np.where(u.t_lower_pp > level, "above", "contains"))
        check(np.array_equal(bounds_class, ref.t_ci_class), "F7-002 pointwise classification mismatch")
        check(ref.bootstrap_ge.between(0, 1).all(), "Invalid bootstrap frequencies")
        sums = [int((mean * 100 >= level).sum()), int(((mean * 100 >= level) != (mean20 * 100 >= level)).sum()),
                int((bounds_class == "contains").sum())]
        check(sums == [count, disagreements, uncertain], "F7-002 threshold totals mismatch")
        plot[f"t_class_{level}"] = bounds_class
        plot[f"bootstrap_ge_{level}"] = ref.bootstrap_ge
        summary[str(level)] = dict(zip(["ge", "prefix_disagreements", "t_ci_contains"], sums))
    return plot, summary, hashes


def surface(table, p, field):
    return table.loc[p, field].to_numpy().reshape(len(Y), len(X))


def interpolator(z):
    return RegularGridInterpolator((Y, X), z, method="linear", bounds_error=True)


def contours(z, level, dense=False):
    x, y = X, Y
    if dense:
        x, y = np.linspace(X[0], X[-1], 181), np.linspace(Y[0], Y[-1], 181)
        ym, xm = np.meshgrid(y, x, indexing="ij")
        z = interpolator(z)((ym, xm))
    return contourpy.contour_generator(x=x, y=y, z=z, name="serial", line_type="Separate",
        corner_mask=False, quad_as_tri=False, z_interp="Linear").lines(level)


def build_paths(table):
    fields = {"n100": "mean100_pp", "n20": "mean20_pp"}
    result, vertices = {}, []
    for dataset, field in fields.items():
        levels = BODY + SUPP if dataset == "n100" else SUPP
        for level in levels:
            for p in P:
                z = surface(table, p, field)
                for dense in (False, True):
                    method = "bilinear181" if dense else "native10"
                    paths = contours(z, level, dense)
                    result[dataset, method, level, p] = paths
                    for branch, points in enumerate(paths):
                        for vertex, (x, y) in enumerate(points):
                            vertices.append((dataset, method, level, p, branch, vertex, x, y))
    data = pd.DataFrame(vertices, columns=["dataset", "method", "threshold_pp", "pcf", "branch", "vertex", "exc", "cr"])
    return result, data


def save(fig, out, name):
    for ext in ("pdf", "svg", "png"):
        opts = {"metadata": {"CreationDate": None, "ModDate": None}} if ext == "pdf" else {}
        if ext == "svg":
            opts["metadata"] = {"Date": None}
        with io.BytesIO() as buffer:
            fig.savefig(buffer, format=ext, dpi=DPI, facecolor="white", **opts)
            (out / f"figure7_{name}.{ext}").write_bytes(buffer.getvalue())
    plt.close(fig)


def labels(ax, *, full=False, heat=False):
    pad = 0.5 if heat else 0
    ax.set(xlim=(X[0]-pad*.01, X[-1]+pad*.01), ylim=(Y[0]-pad*.1, Y[-1]+pad*.1),
           xticks=X[[1, 3, 5, 7, 9]], yticks=Y[[0, 2, 4, 6, 9]])
    if full:
        ax.set(xlabel="exc (MEU)", ylabel="cr")


def draw_paths(ax, paths, dataset, level, colors, styles, width=1.25, pcf=P):
    for p in pcf:
        idx = int(p * 2 - 1)
        for line in paths[dataset, "native10", level, p]:
            ax.plot(*line.T, color=colors[idx], linestyle=styles[idx], linewidth=width,
                    solid_capstyle="round", dash_capstyle="round")


def candidate(paths, out, version):
    is_a = version == "A"
    colors = COLORS_A if is_a else COLORS_B
    styles = ["solid"] * 10 if is_a else DASHES
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_MM/25.4, 5.35), sharex=True, sharey=True)
    fig.subplots_adjust(left=.125, right=.977, top=.945, bottom=.172, wspace=.17, hspace=.27)
    handles = [Line2D([], [], color=c, linestyle=s, linewidth=1.3, label=f"{p:.1f}")
               for p, c, s in zip(P, colors, styles)]
    for i, (ax, level) in enumerate(zip(axes.flat, BODY)):
        labels(ax)
        ax.set_title(f"({chr(97+i)})  Mean coal share = {level}%", loc="left", fontsize=9, fontweight="bold")
        draw_paths(ax, paths, "n100", level, colors, styles)
        if is_a:
            ax.spines[["top", "right"]].set_visible(True)
    fig.supxlabel("Marginal cost of coal extraction, exc (MEU per FU)", y=.107, fontsize=8.5)
    fig.supylabel("Convertible forest rate, cr", x=.026, y=.55, fontsize=8.5)
    fig.legend(handles=handles, ncol=5, loc="lower center", bbox_to_anchor=(.53, .004),
               frameon=False, title="Per capita fuel demand, pcf (FU)", fontsize=7.4,
               title_fontsize=7.6, handlelength=3, columnspacing=1.15)
    save(fig, out, f"candidate_{version}")


def small_multiples(title, *, double=False):
    fig = plt.figure(figsize=(7.15, 11.0 if double else 7.65))
    layout = fig.add_gridspec(2 if double else 1, 1, left=.098, right=.965,
                              top=.888, bottom=.156, hspace=.42)
    axes = []
    for block in layout:
        rows, cols = (4, 3) if double else (5, 2)
        gs = block.subgridspec(rows, cols, wspace=.31, hspace=.62)
        panel = []
        for j in range(10):
            row, col = divmod(j, cols)
            ax = fig.add_subplot(gs[row, col])
            ax.set_title(f"pcf = {P[j]:.1f} FU", fontsize=8.5, loc="left", pad=3)
            if col:
                ax.tick_params(labelleft=False)
            panel.append(ax)
        axes.append(panel)
    fig.suptitle(title, fontsize=13, fontweight="bold", x=.095, ha="left", y=.98)
    fig.supxlabel("Marginal cost of coal extraction, exc (MEU)", y=.111, fontsize=9)
    fig.supylabel("Convertible forest rate, cr", x=.017, fontsize=9)
    return fig, axes


def compact_axes(ax, *, heat=False):
    labels(ax, heat=heat)
    ax.set_xticks([.01, .04, .07, .10])
    ax.set_yticks([.2, .6, 1.0])
    ax.tick_params(labelsize=7.5, length=2.5)


def comparison(paths, out):
    fig, groups = small_multiples("First 20 replicates and all 100 replicates")
    for ax, p in zip(groups[0], P):
        compact_axes(ax)
        for level, color in [(50, "#234f80"), (10, "#a14920")]:
            for dataset, style, width in [("n100", "solid", 1.6), ("n20", (0, (3, 2)), 1.1)]:
                for pts in paths[dataset, "native10", level, p]:
                    ax.plot(*pts.T, color=color, lw=width, ls=style)
    keys = [Line2D([], [], color=c, label=t) for c, t in [("#234f80", "50%"), ("#a14920", "10%")]]
    keys += [Line2D([], [], color="#202020", linestyle=style, label=label)
             for style, label in [("-", "100 runs"), ("--", "Seeds 1–20")]]
    fig.legend(handles=keys, loc="lower center", bbox_to_anchor=(.53, .006), ncol=4, frameon=False)
    save(fig, out, "replication_comparison")


def maps(table, paths, out, field, title, colorbar, cmap, norm, *, bounds_classes=False):
    double = field in ("t_class", "bootstrap_ge")
    levels = SUPP if double else (None,)
    fig, groups = small_multiples(title, double=double)
    for group_index, (group, level) in enumerate(zip(groups, levels)):
        if double:
            top = group[0].get_position().y1
            fig.text(.095, top+.028, f"Mean coal-share threshold = {level}%", fontsize=10, fontweight="bold")
        for ax, p in zip(group, P):
            k = f"{field}_{level}" if double else field
            z = surface(table, p, k)
            if bounds_classes:
                z = np.select([z == "below", z == "contains", z == "above"], [0, 1, 2], default=-1)
            xe = X[0] - .005 + np.arange(11)*.01
            ye = Y[0] - .05 + np.arange(11)*.1
            im = ax.pcolormesh(xe, ye, z, cmap=cmap, norm=norm, shading="flat")
            if field in ("mean100_pp", "bootstrap_ge"):
                for l in SUPP if level is None else (level,):
                    for pts in paths["n100", "native10", l, p]:
                        ax.plot(*pts.T, color="white", lw=1.65, alpha=.9)
                        ax.plot(*pts.T, color="#212121", lw=.85, linestyle="-" if l == 50 else "--")
            compact_axes(ax, heat=True)
    cax = fig.add_axes([.28, .062, .48, .017])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.solids.set_rasterized(False)
    cb.ax.tick_params(labelsize=7.5, length=2)
    if bounds_classes:
        cb.set_ticks([0, 1, 2], labels=["Below", "Includes threshold", "Above"])
    else:
        cb.set_label(colorbar, fontsize=8, labelpad=2)
    save(fig, out, {
        "t_class": "threshold_uncertainty", "bootstrap_ge": "contour_uncertainty",
        "mean100_pp": "full_response_surfaces", "t_halfwidth_pp": "monte_carlo_precision"}[field])


def edge_plot(root, paths, out):
    data = pd.read_csv(root / "figure7_statistical_analysis" / "contour_edge_crossing.csv")
    fig, groups = small_multiples("Contour crossings across bootstrap draws", double=True)
    for group, level in zip(groups, SUPP):
        fig.text(.095, group[0].get_position().y1+.028, f"Mean coal-share threshold = {level}%",
                 fontsize=10, fontweight="bold")
        for ax, p in zip(group, P):
            compact_axes(ax)
            draw_paths(ax, paths, "n100", level, ["#4e4e4e"]*10, ["solid"]*10, .9, pcf=[p])
            selected = data[(data.pcf == p) & (data.threshold_pp == level) & (data.p_cross >= .05)]
            for row in selected.itertuples():
                q = np.array([row.fraction_p05, row.fraction_p50, row.fraction_p95])
                x = row.exc_start + q*.01*(row.varying_axis == "exc")
                y = row.cr_start + q*.1*(row.varying_axis == "cr")
                col = "#0b6390" if row.p_cross >= .95 else "#a55013"
                ax.plot(x[[0, 2]], y[[0, 2]], color=col, lw=2, solid_capstyle="round", clip_on=False)
                ax.plot(x[1], y[1], ".", color=col, ms=2.7, clip_on=False)
    fig.legend(handles=[Line2D([], [], color="#4e4e4e", label="100-run estimate"),
                        Line2D([], [], color="#0b6390", label="Crossing in ≥95% of draws"),
                        Line2D([], [], color="#a55013", label="Crossing in 5–<95% of draws")],
               loc="lower center", bbox_to_anchor=(.53, .006), ncol=3, frameon=False)
    save(fig, out, "contour_crossing_intervals")


def contour_distance(left, right):
    """Approximate symmetric maximum distance, scaled by the grid spacings."""
    from scipy.spatial import cKDTree

    def samples(branches):
        return np.concatenate([
            np.linspace(a, b, 101) for line in branches for a, b in zip(line[:-1], line[1:])
        ]) / [.01, .1]

    if not left or not right:
        return None
    left, right = samples(left), samples(right)
    return max(cKDTree(right).query(left)[0].max(), cKDTree(left).query(right)[0].max())


def contour_diagnostics(paths):
    rows = []
    for level in BODY + SUPP:
        for p in P:
            native = paths["n100", "native10", level, p]
            dense = paths["n100", "bilinear181", level, p]
            first = paths.get(("n20", "native10", level, p))
            rows.append(dict(threshold_pp=level, pcf=p, native_branches=len(native),
                             bilinear181_branches=len(dense), prefix20_branches=None if first is None else len(first),
                             native_vs_bilinear_grid_spacings=contour_distance(native, dense),
                             prefix20_vs_100_grid_spacings=None if first is None else contour_distance(first, native)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table, summary, hashes = load_audited_data(args.root)
    paths, vertices = build_paths(table)
    table.to_csv(args.out / "figure7_plot_data.csv", float_format="%.17g")
    vertices.to_csv(args.out / "figure7_contour_coordinates.csv", index=False, float_format="%.17g")
    contour_diagnostics(paths).to_csv(args.out / "figure7_contour_diagnostics.csv", index=False)
    hashes = {f"figure7_data_integration/{k}": v for k, v in hashes.items()}
    for name in STATS:
        rel = f"figure7_statistical_analysis/{name}"
        hashes[rel] = sha(args.root / rel)
    for folder, name in (("figure7_data_integration", "source_code_provenance.csv"),
                         ("figure7_statistical_analysis", "analyze.py"),
                         ("figure7_statistical_analysis", "analysis_environment.json")):
        rel = f"{folder}/{name}"
        hashes[rel] = sha(args.root / rel)
    settings = {"body_thresholds_pp": BODY, "diagnostic_thresholds_pp": SUPP, "pcf": list(P),
                "cr": list(Y), "exc": list(X), "surface_order": ["cr", "exc"],
                "size_main_mm": [WIDTH_MM, 5.35*25.4], "png_dpi": DPI,
                "native_grid": [10, 10], "comparison_bilinear_grid": [181, 181],
                "contourpy": {"name":"serial", "line_type":"Separate", "corner_mask":False,
                              "quad_as_tri":False, "z_interp":"Linear"},
                "candidate_A_colors": [mpl.colors.to_hex(c) for c in COLORS_A],
                "candidate_B_colors": COLORS_B, "candidate_B_linestyles": DASHES,
                "input_sha256": hashes, "generation_code_sha256": sha(Path(__file__)),
                "environment": {"platform":platform.platform(), "python":platform.python_version(),
                    "numpy":np.__version__, "pandas":pd.__version__, "scipy":scipy_version,
                    "matplotlib":mpl.__version__, "contourpy":contourpy.__version__},
                "audited_values":summary}
    (args.out / "figure7_plot_settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    for candidate_version in ("A", "B"):
        candidate(paths, args.out, candidate_version)
    comparison(paths, args.out)
    maps(table, paths, args.out, "t_class", "Pointwise 95% intervals at the simulated settings", "",
         ListedColormap(["#d5e6f0", "#e49c38", "#295675"]), BoundaryNorm([-.5,.5,1.5,2.5], 3), bounds_classes=True)
    maps(table, paths, args.out, "bootstrap_ge", "Bootstrap variation in threshold classification",
         "Fraction of bootstrap means at or above threshold", "cividis", mpl.colors.Normalize(0, 1))
    maps(table, paths, args.out, "t_halfwidth_pp", "Monte Carlo precision at the simulated settings",
         "Pointwise 95% t-interval half-width (percentage points)", "magma", mpl.colors.Normalize(0, 1.6))
    maps(table, paths, args.out, "mean100_pp", "Mean coal-share response across the simulated settings",
         "Mean coal share (%)", "viridis", mpl.colors.Normalize(0, 100))
    edge_plot(args.root, paths, args.out)


if __name__ == "__main__":
    main()
