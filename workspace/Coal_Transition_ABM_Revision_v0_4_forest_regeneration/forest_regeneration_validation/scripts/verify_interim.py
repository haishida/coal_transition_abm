"""Verify staged results without starting any simulations."""
import collections
import csv
import hashlib
import json
import statistics
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parent
gate=json.loads((HERE/"gate_results.json").read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for name,h in gate["sources_sha256"].items():
    assert sha(ROOT/name)==h
checks=collections.Counter()
for check in gate["checks"]:
    for side in ("first","second"):
        file=HERE/check[side]/"model.csv"
        assert sha(file)==check["sha256"]
    checks[check["test"]]+=1
assert checks=={"v02":9,"v03":9,"observation":27}
assert gate["serial_parallel_equal"]
balance_max=0.
ratio_max=0.
records=[]
by_condition=collections.Counter()
for marker in sorted((HERE/"replicates").glob("*/*/*/run.json")):
    info=json.loads(marker.read_text())
    assert info["status"]=="complete" and info["manifest"]==gate["manifest"]
    assert int(marker.parent.name)==info["seed"]==info["python_seed"]==info["numpy_seed"]==info["mesa_seed"]
    for file,h in info["output_sha256"].items():
        assert sha(marker.parent/file)==h
    with (marker.parent/"forest.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==800
    assert all(int(x["Step"])==i for i,x in enumerate(rows))
    max_val=max(abs(float(x["residual"])) for x in rows)
    max_ratio=max(abs(float(x["residual"]))/float(x["tolerance"]) for x in rows)
    assert max_ratio<=1.
    balance_max=max(balance_max,max_val)
    ratio_max=max(ratio_max,max_ratio)
    condition=marker.parent.parent.parent.name
    by_condition[condition]+=1
    records.append(dict(condition=condition,rho=info["parameters"]["forest_recovery_rate"],seed=info["seed"],
                        peak_rss_bytes=info["peak_rss_bytes"],seconds=info["seconds"],
                        max_abs_residual=max_val,max_residual_over_tolerance=max_ratio,
                        path=str(marker.parent.relative_to(HERE))))
with (HERE/"interim_completed_runs.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]))
    w.writeheader()
    w.writerows(records)
state=dict(status="paused_pending_design",complete_on_disk=len(records),by_condition=by_condition,
           planned_written_total=600,requested_factor_product=1200,source_manifest=gate["manifest"],
           max_abs_residual=balance_max,max_residual_over_tolerance=ratio_max,verified_steps=800*len(records))
(HERE/"interim_status.json").write_text(json.dumps(state,indent=2))
perf=[]
for check in gate["checks"]:
    if check["test"]!="observation":
        continue
    on_dir=HERE/check["first"]
    on=json.loads((on_dir/"run.json").read_text())
    off=json.loads((HERE/check["second"]/"run.json").read_text())
    perf.append((on["seconds"],off["seconds"],on["peak_rss_bytes"],off["peak_rss_bytes"],
                 sum((on_dir/file).stat().st_size for file in ("forest.csv","introduction.csv"))))
for name,heading,key in [("backward_compatibility_report","後方互換性","compat"),
                         ("measurement_invariance_report","計測不変性","observation")]:
    rows=[c for c in gate["checks"] if (c["test"]=="observation")== (key=="observation")]
    body=f"# {heading}検証\n\n合格。800ステップの既存CSVは下記比較全件でバイト単位に一致。\n\n"
    if key=="observation":
        body+="food_02・06・09、各シード1～3、rho 1.0・0.50・0.25の27組。代表1組で直列と4並列の既存・観測・診断CSVも一致。\n\n"
    else:
        body+="v0.2対v0.4のrho 1.0・Falseと、v0.3対v0.4のrho 1.0・Trueを各9組確認。\n\n"
    body+="| 比較 | 条件 | rho | シード | SHA-256 |\n|---|---|---:|---:|---|\n"
    body+="\n".join(f"| {r['test']} | {r['condition']} | {r['rho']} | {r['seed']} | {r['sha256']} |" for r in rows)
    (HERE/(name+".md")).write_text(body+"\n")
(HERE/"resource_balance_validation_report.md").write_text(
    f"# 森林資源収支の検証（中断時点）\n\n保存された{len(records)}反復・{800*len(records):,}更新Stepを確認した。"
    f"最大絶対残差{balance_max:.3e} FU、許容値に対する最大比{ratio_max:.3e}。"
    "全行が仕様の許容値以内。未実行の組はこの評価に含めない。 [反復一覧](interim_completed_runs.csv)\n")
(HERE/"performance_benchmark_report.md").write_text(
    f"# 性能ベンチマーク\n\nMac・論理CPU{gate['cpu_count']}・4並列で観測ON/OFFの27組を比較。"
    f"中央値はON {statistics.median(a[0] for a in perf):.2f}秒、OFF {statistics.median(a[1] for a in perf):.2f}秒。"
    f"対応時間比の中央値は{statistics.median(a[0]/a[1] for a in perf):.2f}倍。"
    f"観測ONの最大RSSは{max(a[2] for a in perf)/2**20:.1f} MiB、追加CSVの中央値は{statistics.median(a[4] for a in perf)/2**10:.1f} KiB。\n")
(HERE/"interim_research_management_summary.md").write_text(
    f"# 研究管理向け中間報告\n\n実装・単体テスト・v0.2/v0.3互換性・計測ON/OFF・代表の並列再現性は合格。"
    f"保存済み{len(records)}反復を検証した。内訳は{dict(by_condition)}。"
    "依頼内の12条件×5水準×各20反復は1,200反復となり、別記の総数600と両立しない。"
    "実行開始前にこの不一致の確認が漏れたため、判明後に停止した。条件間で完了数が異なるため、パイロット全体の統計評価と図の作成は保留。"
    "既存のv0.2・v0.3と既存結果は変更していない。\n\n"
    "[検証一覧](gate_results.json) · [状態](interim_status.json) · [完了反復](interim_completed_runs.csv)\n")
print(json.dumps(state,ensure_ascii=False))
