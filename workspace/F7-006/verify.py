"""Verify source archives and derive trajectory-level observations in a scratch directory."""
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ARCH = ROOT / "OCTOPUS_D3_005"
STARTS = [600, 1400, 2200, 3000, 4600, 6200]
FIG = ("pcf4.0_cr1.0_exc0.01", "pcf4.0_cr1.0_exc0.05", "pcf4.0_cr1.0_exc0.10")
HEADER = b"Step,Population,Annual_coal_production,Coal_share,Coal_favor_share,Average_coal_ratio,Average_coal_cost,Average_wood_cost,Average_coal_mileage,Average_wood_mileage,Cumulative_coal_production,Coal_extraction_cost"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest(data):
    entries = [line.split(maxsplit=1) for line in data.decode().splitlines() if line.strip()]
    result = {path.removeprefix("*"): h for h, path in entries}
    assert len(result) == len(entries)
    return result


def matrix(data, steps):
    head, body = data.split(b"\n", 1)
    assert head.rstrip(b"\r") == HEADER
    lines = body.splitlines()
    assert len(lines) == steps + 1
    assert all(line.count(b",") == 11 for line in lines)
    a = np.fromstring(b",".join(lines), sep=",").reshape(steps + 1, 12)
    assert np.isfinite(a).all() and (a >= 0).all() and (a[:, 3:6] <= 1).all()
    assert np.array_equal(a[:, 0], np.r_[0, np.arange(steps)])
    assert not a[0].any()
    return a[1:]


def observations(a):
    pop, coal, stored, wood_cost = a[:, [1, 2, 3, 7]].T
    wood_positive = wood_cost > 0
    zero = (coal == 0) & ~wood_positive
    assert not ((coal == 0) & (stored != 0)).any()
    assert not ((coal > 0) & ~wood_positive & (stored != 1)).any()
    assert not ((coal > 0) & (stored == 0)).any()
    share = np.where(zero, np.nan, stored)
    wood_inferred = np.full(len(a), np.nan)
    np.divide(coal * (1 - stored), stored, out=wood_inferred, where=stored > 0)
    return pop, coal, stored, share, zero, wood_positive, wood_inferred


def verified_names(z, checksum_name):
    expected = manifest(z.read(checksum_name))
    names = [item.filename for item in z.infolist() if not item.is_dir()]
    assert len(names) == len(set(names))
    print(checksum_name, 'listed', len(expected), 'extras', set(names) - expected.keys(), flush=True)
    assert expected.keys() <= set(names)
    return expected


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    outer = manifest((ARCH / "SHA256SUMS.txt").read_bytes())
    for name, expected in outer.items():
        with (ARCH / name).open("rb") as handle:
            assert hashlib.file_digest(handle, "sha256").hexdigest() == expected, name

    condfile = ROOT / "F7-005_D3-005_conditions_72.csv"
    base = ROOT / "figure7_data_integration"
    short = pd.read_csv(base / "figure7_replicate_summary.csv")
    short = short[short.condition_id.isin(pd.read_csv(condfile).condition_id)]
    assert not short.duplicated(["condition_id", "seed"]).any()
    short = {(r.condition_id, r.seed): r for r in short.itertuples()}
    def catalog(archive):
        return {(item.filename, item.header_offset): item for item in archive.infolist()}

    refs = {}
    windows, events, legacy, fig, runtime_records = [], [], [], [], {}
    with zipfile.ZipFile(next(ARCH.glob("*validation*"))) as rec, zipfile.ZipFile(next(ARCH.glob("*raw*"))) as raw:
        r_hash = verified_names(rec, "RECORDS_SHA256SUMS.txt")
        t_hash = verified_names(raw, "RAW_SHA256SUMS.txt")
        assert rec.read("RAW_SHA256SUMS.txt") == raw.read("RAW_SHA256SUMS.txt")
        extras = {name: digest(rec.read(name)) for name in rec.namelist() if not name.endswith("/") and name not in r_hash}
        for name, expected in r_hash.items():
            assert digest(rec.read(name)) == expected, name
        assert condfile.read_bytes() == rec.read("incoming/" + condfile.name)
        cond = pd.read_csv(condfile).set_index("condition_id", verify_integrity=True)
        assert len(cond) == 72 and len(cond.drop_duplicates(["pcf", "cr", "exc"])) == 72
        assert (cond[["seed_start", "seed_end", "steps"]] == [1, 100, 6400]).all().all()
        assert set(cond[cond.figure6d == 1].index) == set(FIG)
        final = json.loads(rec.read("reports/C3_final_review_v1.json"))
        assert final["result"] == "PASS"
        for name in r_hash:
            if name.endswith("/evaluation_windows.csv"):
                for row in csv.DictReader(io.StringIO(rec.read(name).decode())):
                    key = row["condition_id"], int(row["seed"]), int(row["first_step"])
                    assert key not in refs and [int(row[k]) for k in ("steps", "last_step", "rows")] == [6400, key[2] + 199, 200]
                    refs[key] = [float(row[k]) for k in ("mean_coal_share", "mean_population", "mean_coal_procured")]
        assert len(refs) == 43200
        details = {}
        for name in r_hash:
            if name.endswith("/trajectory_validation.csv"):
                for row in csv.DictReader(io.StringIO(rec.read(name).decode())):
                    key = row["condition_id"], int(row["seed"])
                    assert key not in details and row["status"] == "PASS" and int(row["data_rows"]) == 6401
                    details[key] = row
        sources = {name[7:]: digest(rec.read(name)) for name in r_hash if name.startswith("source/") and name.endswith((".py", ".txt")) and "SUMS" not in name}
        historical = {}
        catalogs = {}
        figzip = ROOT / "Coal_Transition_ABM_Revision_v0_2/results_fig6d_100runs.zip"
        historical[figzip] = zipfile.ZipFile(figzip)
        common_parameters = None
        seen = set()
        row_count = 0
        for name, expected in t_hash.items():
            data = raw.read(name)
            assert digest(data) == expected, name
            if not name.endswith("/standard.csv"):
                continue
            _, batch, cid, run, _ = name.split("/")
            seed = int(run.removeprefix("run_"))
            key = cid, seed
            assert key not in seen and key in details and details[key]["sha256"] == expected
            assert int(details[key]["bytes"]) == len(data)
            seen.add(key)
            directory = name.rsplit("/", 1)[0]
            complete = json.loads(raw.read(directory + "/complete.json"))
            computed = json.loads(raw.read(directory + "/computed.json"))
            identity = complete["identity"]
            check = cond.loc[cid]
            params = dict(zip(("fuel_needs_pc", "cultivable_rate", "ex_cost_Coal"), (check.pcf, check.cr, check.exc)))
            assert identity["task"] == dict(batch_id=batch, condition_id=cid, experiment_id="D3-005", parameters=params, seed=seed, steps=6400)
            assert complete["status"] == "COMPLETE" and complete["output"] == dict(bytes=len(data), rows=6401, sha256=expected)
            assert computed["seed_arguments"] == dict(python_random=seed, numpy_random=seed, mesa_model=seed)
            assert all(t_hash[directory + "/" + file] == h for file, h in complete["record_hashes"].items())
            assert identity["source_hashes"] == computed["source_hashes_before"] == computed["source_hashes_after"] == sources
            assert identity["runtime_identity"]["source_hashes"] == sources
            fixed = identity["effective_parameters"].copy()
            assert {k: fixed.pop(k) for k in params} == params
            assert fixed.pop("a_0") == check.exc
            if common_parameters is None:
                common_parameters = fixed
            assert common_parameters == fixed
            runtime_records.setdefault(batch, identity["runtime_identity"])
            assert runtime_records[batch] == identity["runtime_identity"]
            a = matrix(data, 6400)
            row_count += len(a) + 1
            pop, coal, stored, share, zero, wood_positive, inferred = observations(a)
            for start in STARTS:
                sl = slice(start, start + 200)
                means = [metric[sl].mean() for metric in (stored, pop, coal)]
                assert np.allclose(means, refs.pop((*key, start)), rtol=1e-13, atol=1e-13)
                finite = share[sl][np.isfinite(share[sl])]
                windows.append((*key, start, start + 199, *means, finite.mean() if len(finite) else np.nan,
                                len(finite), zero[sl].sum(), (pop[sl] == 0).sum(), wood_positive[sl].sum(),
                                ((coal[sl] == 0) & wood_positive[sl]).sum(),
                                np.nansum(inferred[sl]) / 200, ((coal[sl] == 0) & wood_positive[sl]).sum() == 0))
            zeros = np.flatnonzero(pop == 0)
            positives = np.flatnonzero(pop > 0)
            after = zeros[zeros > positives[0]] if len(positives) else zeros[:0]
            events.append((*key, len(zeros), zeros[0] if len(zeros) else -1, (zeros < 30).any(),
                           (zeros >= 30).any(), len(after) > 0 and positives[-1] > after[0], pop[-1] == 0,
                           positives[-1] if len(positives) else -1, zero.sum(), ((coal == 0) & wood_positive).sum()))
            if cid in FIG:
                member = f"results_fig6d_100runs/F6d_exc{int(round(check.exc * 100)):03d}/run_{seed:04d}.csv"
                prior = historical[figzip].read(member)
                old_sha = digest(prior)
                source, expected_sha = figzip, old_sha
            else:
                ref = short[key]
                source = ROOT / ref.source
                if source not in historical:
                    historical[source] = zipfile.ZipFile(source)
                member, expected_sha = ref.member, ref.result_sha256
                candidates = [item for item in historical[source].infolist() if item.filename == member]
                item = next(item for item in candidates if item.header_offset == ref.member_offset)
                prior = historical[source].read(item)
                old_sha = digest(prior)
                assert old_sha == expected_sha
            old = matrix(prior, 800)
            _, _, prev_stored, prev_share, _, _, _ = observations(old)
            if cid not in FIG:
                assert np.isclose(np.nanmean(prev_share[600:]), ref.coal_share_late_mean, rtol=1e-13, atol=1e-13)
            prefix = b"\n".join(data.split(b"\n", 802)[:802]) + b"\n"
            differs = np.flatnonzero(np.any(a[:800] != old, axis=1))
            legacy.append((*key, str(source.relative_to(ROOT)), member, old_sha, digest(prefix), prefix == prior,
                           len(differs) == 0, differs[0] if len(differs) else -1,
                           prev_stored[600:].mean(), np.nanmean(prev_share[600:])))
            if cid in FIG:
                fig.append((cid, seed, pop, coal, share, stored, zero, old[:, 3], prev_share))
            if len(seen) % 1000 == 0:
                print("verified trajectories", len(seen), flush=True)
        assert not refs and seen == set(details) == {(cid, s) for cid in cond.index for s in range(1, 101)}
        assert row_count == 46087200
        for z in historical.values():
            z.close()
    pd.DataFrame(windows, columns="condition_id seed start end stored_share population coal_procured share defined_steps zero_fuel_steps zero_population_steps wood_positive_steps wood_only_steps wood_inferred_lower_mean wood_mean_identifiable".split()).to_csv(out / "replicate_windows.csv", index=False)
    pd.DataFrame(events, columns="condition_id seed zero_population_steps first_zero_population_step pre_coal_zero post_coal_zero recovered_after_positive_and_zero final_zero_population last_positive_population_step zero_fuel_steps wood_only_steps".split()).to_csv(out / "population_events.csv", index=False)
    pd.DataFrame(legacy, columns="condition_id seed archive member historical_sha256 long_prefix_sha256 byte_equal numeric_equal first_different_step historical_stored_share historical_share".split()).to_csv(out / "prefix_comparison.csv", index=False)
    np.savez_compressed(out / "fig6.npz", cid=[r[0] for r in fig], seed=[r[1] for r in fig],
                        **{k: np.stack([r[i] for r in fig]) for i, k in enumerate(
                            ["population", "coal", "share", "stored", "zero", "old_stored", "old_share"], 2)})
    inputs = {str(condfile.relative_to(ROOT)): digest(condfile.read_bytes()), **{f"{ARCH.name}/{name}": h for name, h in outer.items()}}
    for path in [ARCH / "SHA256SUMS.txt", base / "figure7_replicate_summary.csv", figzip]:
        with path.open("rb") as file:
            inputs[str(path.relative_to(ROOT))] = hashlib.file_digest(file, "sha256").hexdigest()
    (out / "verification.json").write_text(json.dumps(dict(trajectories=len(seen), data_rows=row_count, windows=len(windows),
        d3_final_result=final["result"], records_hashed=len(r_hash), raw_members_hashed=len(t_hash),
        unlisted_record_members=extras, source_hashes=sources, common_parameters=common_parameters, runtime_by_batch=runtime_records, input_hashes=inputs), indent=2) + "\n")
    print("PASS: transferred files, manifests, production receipts, trajectories and recomputed windows", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
