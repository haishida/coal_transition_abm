"""Check saved condition and window statistics without trajectory archives."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

WORK = Path(__file__).resolve().parents[1] / "workspace"

def read(name):
    return pd.read_csv(WORK / name, float_precision="round_trip")

def main():
    summary = read("figure7_statistical_analysis/condition_uncertainty_summary.csv")
    reference = read("figure7_data_integration/figure7_condition_summary.csv")
    merged = summary.merge(reference, on=["condition_id", "pcf", "cr", "exc"], validate="one_to_one")
    assert len(merged) == len(summary) == len(reference) == 1000
    assert (merged.n_valid == merged.valid_replicates).all() and (merged.n_valid == 100).all()
    for column, original in (("mean_pp", "coal_share_mean"), ("sd_pp", "coal_share_sd"),
                             ("t_lower_pp", "coal_share_ci95_lower"), ("t_upper_pp", "coal_share_ci95_upper")):
        np.testing.assert_allclose(merged[column], 100*merged[original], atol=1e-10, rtol=0)
    half = t.ppf(.975, merged.n_valid-1) * merged.sd_pp / np.sqrt(merged.n_valid)
    np.testing.assert_allclose(half, merged.t_halfwidth_pp, atol=1e-10, rtol=0)
    print("PASS: 1,000 F7 means, SD and Student intervals (1e-10 percentage points)")

    data = read("F7-006/data/replicate_windows.csv")
    stats = read("F7-006/data/condition_window_statistics.csv")
    assert len(data) == 43200 and not data.duplicated(["condition_id","seed","start"]).any()
    assert set(data.start) == {600, 1400, 2200, 3000, 4600, 6200}
    assert data.end.eq(data.start + 199).all()
    for metric in ("share","stored_share","population","coal_procured","wood_inferred_lower_mean"):
        groups = data.groupby(["condition_id","start"])[metric].agg(["count","mean","std"])
        expected = stats[(stats.metric == metric) & (stats.start != "historical")].copy()
        assert len(expected) == len(groups) == 432
        expected["start"] = expected.start.astype(int)
        expected = expected.set_index(["condition_id","start"]).sort_index()
        scale = 100 if metric in ("share","stored_share") else 1
        np.testing.assert_array_equal(groups["count"], expected["n"])
        for source,target in (("mean","mean"),("std","sd")):
            np.testing.assert_allclose(scale*groups[source], expected[target], rtol=1e-12, atol=1e-10)
    print("PASS: six D3-005 windows and five saved metrics (rtol 1e-12, atol 1e-10)")

if __name__ == "__main__":
    main()
