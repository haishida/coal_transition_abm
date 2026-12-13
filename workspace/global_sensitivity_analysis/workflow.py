"""Resume T8-001, compare independent output, and verify the submission archive."""
import fcntl
import json
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from analysis import OUT, ROOT, SOURCE, sha

PACKAGE = ROOT / "global_sensitivity_analysis_review_package.zip"
STATE = OUT / ".progress.json"
INPUTS = [SOURCE / f"figure7_{kind}_summary.csv" for kind in ("replicate","condition")]
ANALYSIS_OUTPUTS = [p+".csv" for p in """
response_variable_inventory input_distribution_weights total_variance_decomposition
functional_anova_variance_components sensitivity_indices bootstrap_confidence_intervals
parameter_ranking_stability finite_replication_bias_estimates replication_count_sensitivity
main_effect_curves two_way_interaction_surfaces three_way_interaction_summary
conditional_effect_curves local_finite_differences input_distribution_robustness
parameter_subdomain_sensitivity response_variable_comparison decomposition_validation
bootstrap_draws bootstrap_pairwise_differences""".split()]
REPORTS = [p+".md" for p in """
input_data_validation_report global_sensitivity_methodology total_variance_decomposition_report
functional_anova_report sobol_type_indices_report finite_replication_bias_report
bootstrap_uncertainty_report main_effect_analysis interaction_effect_analysis
input_distribution_robustness_report response_variable_comparison_report manuscript_implications
execution_report research_management_summary manuscript_results_draft reviewer_response_evidence
management_update_T8_001 data_dictionary""".split()]


def signature(paths):
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}


def run(script, log, *args):
    with log.open("w") as f:
        subprocess.run([sys.executable,str(OUT/script),*map(str,args)],stdout=f,stderr=subprocess.STDOUT,check=True)


def reproduce():
    with tempfile.TemporaryDirectory(prefix="t8_replay_") as tmp:
        other = Path(tmp)
        log = OUT/"reproducibility.log"
        run("analysis.py",log,other)
        for name in ANALYSIS_OUTPUTS:
            if sha(OUT/name) != sha(other/name):
                raise ValueError(f"Reproduction differs: {name}")
        with log.open("a") as f:
            f.write(f"PASS. Independent execution reproduced all {len(ANALYSIS_OUTPUTS)} statistical CSVs byte for byte.\n")


def plot_files():
    return sorted((OUT/"figures").glob("*/*.*"))


def package_files():
    names = [*ANALYSIS_OUTPUTS,*REPORTS,"input_column_dictionary.csv","processing_environment.json",
             "plot_environment.txt","analysis.py","test_analysis.py","plot.py","report.py","workflow.py","resume.sh",
             "analysis.log","validation.log","reproducibility.log","plot.log","report.log","README.md"]
    return [OUT/n for n in names]+plot_files()


def verify_archive(path, members):
    with zipfile.ZipFile(path) as archive:
        expected={p.relative_to(ROOT).as_posix():p for p in members}
        assert len(archive.namelist()) == len(expected) and set(archive.namelist()) == set(expected)
        assert archive.testzip() is None
        for name,p in expected.items():
            assert archive.read(name) == p.read_bytes(), name
    return len(expected)


def pack():
    members=package_files()
    manifest=OUT/"SHA256SUMS.txt"
    manifest.write_text("".join(f"{sha(p)}  {p.relative_to(OUT)}\n" for p in sorted(members)))
    members.append(manifest)
    tmp=PACKAGE.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for p in sorted(members):
            archive.write(p,p.relative_to(ROOT).as_posix())
    verify_archive(tmp,members)
    tmp.replace(PACKAGE)
    count=verify_archive(PACKAGE,members)
    content=f"PASS: ZIP CRC / member inventory / byte equality with originals ({count}/{count}).\nSHA-256 {sha(PACKAGE)}\n"
    (OUT/"package_verification.txt").write_text(content)
    print(content,end="")


def main():
    state=json.loads(STATE.read_text()) if STATE.exists() else {}

    def stage(name, inputs, outputs, action):
        expected=signature(inputs)
        before=state.get(name,{})
        current=outputs()
        if current and all(p.is_file() for p in current) and before.get("inputs")==expected and before.get("outputs")==signature(current):
            print(f"{name}: verified existing outputs",flush=True)
            return
        print(f"{name}: running",flush=True)
        start=time.perf_counter()
        action()
        state[name]={"inputs":expected,"outputs":signature(outputs()),"seconds":time.perf_counter()-start}
        temp=STATE.with_suffix(".tmp")
        temp.write_text(json.dumps(state,indent=2)+"\n")
        temp.replace(STATE)
        print(f"{name}: complete",flush=True)

    paths=lambda names:[OUT/n for n in names]
    source=[ROOT/"Coal_Transition_ABM_Revision_v0_2"/n for n in ("model.py","agents.py","params.py","stats.py","experiment_runner.py")]
    stats_paths=paths(ANALYSIS_OUTPUTS)
    stage("analysis",INPUTS+source+paths(["analysis.py"])+[SOURCE/"SHA256SUMS.txt"],
          lambda: stats_paths+paths(["analysis.log","processing_environment.json"]),
          lambda: run("analysis.py",OUT/"analysis.log"))
    stage("unit_validation",paths(["analysis.py","test_analysis.py"]),
          lambda: paths(["validation.log"]),lambda: run("test_analysis.py",OUT/"validation.log"))
    stage("byte_reproduction",INPUTS+stats_paths+paths(["analysis.py","workflow.py"]),
          lambda: paths(["reproducibility.log"]),reproduce)
    def figures():
        run("plot.py",OUT/"plot.log")
        artifacts=plot_files()
        assert len(artifacts)==84
        assert all(p.stat().st_size>1000 for p in artifacts)
        assert all(p.with_suffix(".png" if p.suffix==".pdf" else ".pdf").is_file() for p in artifacts)
    stage("figures",stats_paths+paths(["plot.py","analysis.py"]),
          lambda: plot_files()+paths(["plot_environment.txt","plot.log"]),figures)
    stage("reports",stats_paths+paths(["report.py","processing_environment.json","plot_environment.txt"])+[SOURCE/"data_dictionary.csv"],
          lambda: paths(REPORTS+["input_column_dictionary.csv","report.log"]),
          lambda: run("report.py",OUT/"report.log"))
    stage("package",package_files(),
          lambda: [PACKAGE,*paths(["SHA256SUMS.txt","package_verification.txt"])],pack)
    manifest=OUT/"SHA256SUMS.txt"
    count=verify_archive(PACKAGE,[*package_files(),manifest])
    print(f"Final verification: {count} files, SHA-256 {sha(PACKAGE)}",flush=True)


if __name__=="__main__":
    with (OUT/".workflow.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("T8-001 is already running on this Mac.")
        main()
