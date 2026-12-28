# Transport distance sensitivity

Supporting material for *Conditions for Coal Dependence in Preindustrial Agrarian Societies: An Agent-Based Analysis of the Fuelwood-to-Coal Transition*.

This [GitHub v2.1.0 release](https://github.com/haishida/coal_transition_abm/releases/tag/v2.1.0) is paired with the [Zenodo dataset version 1.1.0](https://doi.org/10.5281/zenodo.25702278). The earlier [GitHub v2.0.0 release](https://github.com/haishida/coal_transition_abm/releases/tag/v2.0.0) and [Zenodo dataset version 1.0.0](https://doi.org/10.5281/zenodo.25149428) provide the baseline package and reused trajectories.

## Design and environment

A uses Chebyshev and B uses Euclidean distance for wood and coal transport costs. The Moore neighborhood and spatial-band geometry use Chebyshev distance. Experiment I has six conditions and 100 matched seed pairs per condition. Experiment II has 1,000 conditions and 20 matched seed pairs per condition. The first 20 pairs in each of the six overlapping conditions appear in both experiment summaries and once in the trajectory inventory. A/B share designated Python, NumPy and Mesa seeds. Each trajectory has 800 updates. Steps 600–799 form the evaluation window.

The pilot cluster recorded Linux, Python 3.13.5, Mesa 3.2.0, NumPy 2.3.5 and pandas 2.3.3. The candidate was tested on macOS with these four versions, SciPy 1.16.3 and Matplotlib 3.10.8. The frozen derived model is in `01_Code_and_Environment`. The inherited v0.2 package lives under `revision-2026/workspace`.

From this directory, with Python 3.13 available:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
PYTHONPATH=01_Code_and_Environment python -B test_distance.py
python -B 01_Code_and_Environment/run_distance.py chebyshev 2 8 5 1 scratch/A --steps 35
python -B 01_Code_and_Environment/run_distance.py euclidean 2 8 5 1 scratch/B --steps 35
```

Use a fresh output location. Omit `--steps` for 800 updates and add `--spatial` for Experiment I. The batch runner accepts the CSVs under `03_Job_Management/production_batches_v01` and a positive `--workers` count. A full rerun requires 21,080 new trajectories and was scheduled across eight production batches plus a pilot. Use the short commands to check the installation and the archived workflow to reproduce the analyses.

## Reproduce from saved outputs

Download each ZIP named in `settings/run_inventory.csv` into an archive directory. Keep archive basenames unchanged. Reused trajectories are available from Zenodo v1.0.0. The nine additional ZIPs accompany [Zenodo dataset version 1.1.0](https://doi.org/10.5281/zenodo.25702278). Check the SHA-256 lists supplied with the respective dataset versions. ASCII paths in commands are examples.

```sh
python -B analysis/rebuild_from_archives.py /path/to/archives settings/run_inventory.csv settings/shared_effective_settings.json scratch/extracted
python -B analysis/summarize.py scratch/extracted scratch/analysis
python -B analysis/compare_baseline.py scratch/analysis settings/figure7_condition_summary.csv
python -B analysis/report_findings.py scratch/analysis
python -B analysis/plot_results.py scratch/analysis
```

For the aggregate-only workflow, pass `results` as the first argument to `summarize.py`. The new-run validator checks settings, seeds, file hashes and observation steps. The archive extractor checks the reused trajectory hashes and calculates their late-window coal-share means. See the [data dictionary](data-dictionary.md) for units and missing values.

Source code is MIT. New experimental data and the data dictionary are CC BY 4.0. Inherited files retain their published licensing and attribution.

To match the accepted plotting environment, use Python 3.12.16 with SciPy 1.18.1 and Matplotlib 3.11.2 for the analysis scripts. The workflow also runs with the versions in `requirements.txt`. With SciPy 1.16.3 the same run-level values, condition means and classifications were obtained, and the interval bounds differed by less than 4 × 10⁻¹⁰ in the recorded units. Figure layout reflects the Matplotlib and font environment.

In a macOS spot check, the two 800-update runs at pcf=2.5, cr=0.6, exc=0.01, seed 1 took approximately 17–18 seconds per run with spatial observation enabled. Both ran concurrently. Times vary across conditions and hardware.
