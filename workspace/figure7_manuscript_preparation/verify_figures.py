"""Verify the deliverables against the grid and check PDF/PNG/SVG integrity."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify_geometry(folder):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from make_figures import BODY, SUPP, P, X, Y, keyed, surface, interpolator

    table = keyed(pd.read_csv(folder / "figure7_plot_data.csv", float_precision="round_trip"))
    data = pd.read_csv(folder / "figure7_contour_coordinates.csv", float_precision="round_trip")
    groups = data.groupby(["dataset", "method", "threshold_pp", "pcf"])
    check(data[["exc", "cr"]].notna().all().all(), "Nonfinite coordinates")
    check(data.exc.between(X[0]-1e-14, X[-1]+1e-14).all() and
          data.cr.between(Y[0]-1e-14, Y[-1]+1e-14).all(), "Coordinate outside simulated grid")
    fig, ax = plt.subplots()
    maximum = 0.0
    counted = 0
    for series, levels in [("n100", BODY + SUPP), ("n20", SUPP)]:
        field = "mean100_pp" if series == "n100" else "mean20_pp"
        for pcf in P:
            fit = interpolator(surface(table, pcf, field))
            for method, size in [("native10", 10), ("bilinear181", 181)]:
                x, y = np.linspace(X[0], X[-1], size), np.linspace(Y[0], Y[-1], size)
                ym, xm = np.meshgrid(y, x, indexing="ij")
                z = fit((ym, xm))
                for level in levels:
                    key = (series, method, level, pcf)
                    if not z.min() < level < z.max():
                        check(key not in groups.groups, f"Unexpected line: {key}")
                        continue
                    counted += 1
                    ax.clear()
                    reference = ax.contour(x, y, z, levels=[level], algorithm="mpl2014").allsegs[0]
                    actual = list(groups.get_group(key).groupby("branch"))
                    # On these grids, mpl2014 and serial must preserve the same branches.
                    check(len(reference) == len(actual), f"Branch count changed: {key}")
                    for branch, fragment in actual:
                        xy = fragment[["exc", "cr"]].to_numpy()
                        check(len(xy) >= 2 and np.array_equal(fragment.vertex, np.arange(len(xy))),
                              f"Invalid file sequence: {key}, {branch}")
                        on_x = np.min(abs(xy[:, 0, None]-x), axis=1) <= 1e-13
                        on_y = np.min(abs(xy[:, 1, None]-y), axis=1) <= 1e-13
                        check((on_x | on_y).all(), f"Vertex is off both grid edges: {key}")
                        error = float(abs(fit(np.clip(xy[:, ::-1], [Y[0], X[0]], [Y[-1], X[-1]]))-level).max())
                        maximum = max(error, maximum)
                        check(error < 1e-9, f"Vertex bilinear residual {error:g} pp: {key}")
    check(counted == groups.ngroups, "CSV contains unexpected contour keys")
    plt.close(fig)
    return {"groups_checked": counted, "vertices_checked": len(data), "max_vertex_residual_pp": maximum}


def verify_formats(folder):
    from pypdf import PdfReader
    from PIL import Image

    results = {}
    for path in sorted(folder.glob("figure7_*.pdf")):
        pdf = PdfReader(path, strict=True)
        check(len(pdf.pages) == 1, f"Unexpected PDF page count: {path}")
        page = pdf.pages[0]
        text = page.extract_text()
        check("rate" in text and "extraction" in text and "\ufffd" not in text, f"PDF text missing: {path}")
        resources = page["/Resources"].get_object()
        fonts = []
        for fref in resources["/Font"].get_object().values():
            font = fref.get_object()
            if "/DescendantFonts" in font:
                font = font["/DescendantFonts"][0].get_object()
            descriptor = font["/FontDescriptor"].get_object()
            check(any(k in descriptor for k in ("/FontFile", "/FontFile2", "/FontFile3")),
                  f"Unembedded font: {path}")
            fonts.append(str(font["/BaseFont"]))
        check(not page.images and fonts, f"Expected vector artwork with embedded fonts: {path}")
        width_mm = float(page.mediabox.width) * 25.4 / 72
        height_mm = float(page.mediabox.height) * 25.4 / 72
        if "candidate" in path.name:
            check(abs(width_mm-138.6) < .001, "Main figure width")
        with Image.open(path.with_suffix(".png")) as png:
            check(all(abs(d-600) < .1 for d in png.info["dpi"]), "PNG resolution")
            check(abs(png.width-width_mm/25.4*600)<2 and abs(png.height-height_mm/25.4*600)<2,
                  "PNG and PDF sizes disagree")
            check(png.mode == "RGB" or (png.mode == "RGBA" and png.getchannel("A").getextrema() == (255,255)),
                  "Expected opaque figure")
            png.load()
            pixels = list(png.size)
        svg = ElementTree.parse(path.with_suffix(".svg"))
        ns = {"s":"http://www.w3.org/2000/svg"}
        check(svg.findall(".//s:path", ns) and svg.findall(".//s:text", ns), "SVG's paths or text missing")
        results[path.name] = {"width_mm": width_mm, "height_mm": height_mm, "pixels": pixels, "fonts": fonts}
    check(len(results) == 8, "Expected two candidates and six supplemental figures")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["geometry", "formats"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    results = verify_geometry(args.folder) if args.mode == "geometry" else verify_formats(args.folder)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
