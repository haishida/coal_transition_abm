# Coal transition ABM — revision reproducibility package

Hazuki Ishida. This repository provides model code, analysis scripts, and selected data for an agent-based study of the fuelwood-to-coal transition in preindustrial societies. The earlier software version remains available under the GitHub tag v1.0.0. When using these materials, please cite the corresponding versioned release and associated dataset. See [CITATION.cff](CITATION.cff) for citation guidance.

## Reproduce saved results and selected figures

Extract the archive and enter its revision-2026 directory. Verify checksums with shasum -a 256 -c manifests/SHA256SUMS on macOS or sha256sum -c manifests/SHA256SUMS on Linux. Use Python 3.13.5 and install the pinned dependencies from [requirements-analysis.txt](environments/requirements-analysis.txt). Create outputs in a clean working directory. Matplotlib uses DejaVu Sans for the documented comparison.

```sh
python3 -B validation/check_saved_statistics.py
python3 -B analysis/figure7_approved.py new-figure7
python3 -B analysis/figure8.py new-figure8
python3 -B analysis/figure10_approved/render.py new-figure10
python3 -B experiments/HYS-001/check_saved.py
cp -R experiments/HYS-001 new-hys
mkdir new-hys/figures
python3 -B new-hys/build_figures.py
```

The first command verifies F7 condition summaries and D3-005 six-window statistics. The HYS check uses the official saved statistics and reports the final matched contrasts. The [HYS data dictionary](experiments/HYS-001/data-dictionary.md) defines the condition and arm data. Archived model and analysis sources support provenance. The package workflow covers selected saved-data outputs. The T6 supplemental table checks and full long-horizon table builder used other materials in the earlier preparation candidate. The supplementary TeX, PDFs, original Figure 2 artwork, private execution records and operational inputs are outside this release scope. The Figure 2 illustrative seed is undocumented. An isolated Linux replay, full 800-update replay and complete redrawing remain outside the current verification record.

## Trajectory data and licensing

See [planned deposit inventory](docs/deposit-inventory.csv) for the separate local candidate data archives. The proposed archive grouping covers F7 formal results, historical Figure 6(d) references, D3-005, HYS formal standard and extended observations, and supporting documentation. Use its checksum and member inventories to verify the archives after release. No data identifier has been assigned.

Code specifically identified as MIT is covered by the existing [MIT notice](LICENSE). See the [file-license inventory](manifests/file-licenses.csv) for the exact per-file grants and [data license notice](LICENSE-data-CC-BY-4.0.md) for attribution. CC BY 4.0 applies to the listed data and dictionaries. Release documentation carries its stated terms.
