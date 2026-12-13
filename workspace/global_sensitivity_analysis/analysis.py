"""T8-001 discrete factorial decomposition, version 1.0."""
import hashlib
import itertools
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
SOURCE = ROOT / "figure7_data_integration"
FACTORS = ("pcf", "cr", "exc")
LEVELS = np.arange(1, 11)[:, None] * [0.5, 0.1, 0.01]
KEYS = [f"{p}_index" for p in FACTORS]
COLUMNS = ["coal_share_late_mean", "population_late_mean", "coal_procured_late_mean"]
RESPONSES = ["coal_share", "population", "coal_procured", "ge10", "ge50", "ge80"]
SUBSETS = list(itertools.chain.from_iterable(itertools.combinations(range(3), k) for k in (1, 2, 3)))
TERMS = ["*".join(FACTORS[i] for i in s) for s in SUBSETS]
CONTAINS = np.array([[i in s for i in range(3)] for s in SUBSETS])
NAMES = ["total", "parameter", "stochastic", "parameter_share", "stochastic_share",
         *[f"V_{u}" for u in TERMS], *[f"S_{u}" for u in TERMS],
         *[f"ST_{p}" for p in FACTORS], *[f"ST_minus_S_{p}" for p in FACTORS],
         *[f"total_share_{u}" for u in TERMS], "interaction_share"]
B, SEED, TOL = 2000, 8001, 5e-12
GRID = list(itertools.product(range(10), repeat=3))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(name, data):
    frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    path = OUT / (name + ".csv")
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False, float_format="%.16g")
    tmp.replace(path)


def metadata(name, content):
    (OUT / name).write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n")


def load():
    manifests = dict(line.split()[::-1] for line in (SOURCE / "SHA256SUMS.txt").read_text().splitlines() if line.strip())
    info = {}
    frames = []
    for kind in ("replicate", "condition"):
        path = SOURCE / f"figure7_{kind}_summary.csv"
        digest = sha(path)
        assert digest == manifests[path.name], path
        frame = pd.read_csv(path, low_memory=False)
        info[path.name] = {"sha256": digest, "rows": len(frame), "columns": list(frame)}
        frames.append(frame)
    rep, cond = frames
    assert len(rep) == 100000 and len(cond) == 1000
    for frame in frames:
        assert set(frame.model_version) == {"v0.2"}
        idx = frame[KEYS].to_numpy()
        assert np.all((idx >= 1) & (idx <= 10))
        np.testing.assert_allclose(frame[list(FACTORS)], LEVELS[idx - 1, np.arange(3)], atol=1e-12, rtol=0)
        expected_ids = [f"pcf{a:.1f}_cr{b:.1f}_exc{c:.2f}" for a,b,c in frame[list(FACTORS)].to_numpy()]
        assert (frame.condition_id == expected_ids).all()
    assert not rep.duplicated(KEYS + ["seed"]).any()
    assert not cond.duplicated(KEYS).any()
    assert set(rep.seed) == set(range(1, 101))
    assert (rep.seed == rep.filename_seed).all()
    recorded = rep.effective_seed_recorded.notna()
    assert (rep.loc[recorded, "seed"] == rep.loc[recorded, "effective_seed_recorded"]).all()
    assert (rep.validation == "valid").all() and (rep.late_rows == 200).all()
    assert ((rep.valid_share_steps > 0) & (rep.valid_share_steps + rep.undefined_share_steps == 200)).all()
    assert (rep.data_rows == 801).all()
    assert (cond[["expected_replicates", "actual_replicates", "structurally_valid_replicates", "valid_replicates"]] == 100).all().all()
    values = rep.sort_values(["seed", *KEYS])[COLUMNS].to_numpy()
    assert np.isfinite(values).all()
    assert np.all((values[:,0] >= 0) & (values[:,0] <= 1)) and np.all(values[:,1:] >= 0)
    array = np.column_stack([values, values[:,0,None] >= [.1,.5,.8]]).reshape(100,10,10,10,6)
    cond = cond.sort_values(KEYS)
    means = array.mean(axis=0).reshape(1000,6)
    compare = ["coal_share_mean", "population_late_mean_mean", "coal_procured_late_mean_mean", "fraction_ge_80_among_defined"]
    np.testing.assert_allclose(means[:,[0,1,2,5]], cond[compare], rtol=1e-12, atol=1e-12)
    info["late_undefined_steps"] = int(rep.undefined_share_steps.sum())
    info["replicates_with_late_undefined_steps"] = int((rep.undefined_share_steps > 0).sum())
    info["seed"] = {"effective_recorded": int(recorded.sum()), "confirmation": rep.seed_confirmation.value_counts().to_dict(),
                    "sources": rep.machine.value_counts().to_dict()}
    info["condition_mean_max_abs_difference"] = dict(zip(compare, np.max(abs(means[:,[0,1,2,5]] - cond[compare].to_numpy()), axis=0)))
    return array, info


def average(x, weights, axes):
    for i in axes:
        shape = [1]*5
        shape[i+1] = 10
        x = (x * weights[i].reshape(shape)).sum(axis=i+1, keepdims=True)
    return x


def components(x, weights):
    grand = average(x, weights, range(3))
    effects = {}
    for s in SUBSETS:
        val = average(x, weights, set(range(3)) - set(s)) - grand
        for t in effects:
            if set(t) < set(s):
                val = val - effects[t]
        effects[s] = val
    return grand, effects


def ratio(num, den):
    return np.divide(num, den, out=np.full(np.broadcast_shapes(np.shape(num), np.shape(den)), np.nan), where=den != 0)


def scores(m, q, weights, validate=False):
    grand, effects = components(m, weights)
    spatial = lambda x: average(x, weights, range(3))[:,0,0,0,:]
    parameter = spatial((m-grand)**2)
    stochastic = spatial(q)
    total = spatial(q + (m-grand)**2)
    # Exact constant grids have mathematically zero between-condition variance.
    active = weights[0][:,None,None]*weights[1][None,:,None]*weights[2][None,None,:] > 0
    parameter = np.where(np.ptp(m[:,active,:], axis=1) == 0, 0, parameter)
    pieces = np.stack([spatial(e**2) for e in effects.values()], axis=1)
    pieces = np.where(parameter[:,None,:] == 0, 0, pieces)
    total = np.where((parameter == 0) & (stochastic == 0), 0, total)
    s = ratio(pieces, parameter[:,None,:])
    st = np.einsum("bur,ui->bir", s, CONTAINS)
    result = np.concatenate([
        np.stack([total, parameter, stochastic, ratio(parameter,total), ratio(stochastic,total)], axis=1),
        pieces, s, st, st-s[:,:3], ratio(pieces,total[:,None,:]), s[:,3:].sum(axis=1)[:,None,:]
    ], axis=1)
    if not validate:
        return result
    records = []
    assert len(m) == 1
    gij = [(i,j,spatial(a*b)[0]) for (i,a),(j,b) in itertools.combinations(enumerate(effects.values()),2)]
    recon = grand + sum(effects.values())
    scale = np.maximum(1, np.max(abs(m), axis=(1,2,3))[0])
    checks = {"reconstruction_max_abs": np.max(abs(recon-m), axis=(1,2,3))[0],
              "variance_additivity": abs(pieces.sum(axis=1)[0]-parameter[0]),
              "total_identity": abs(total[0]-parameter[0]-stochastic[0]),
              "total_shares_sum_error": np.where(total[0]>0, abs(result[0,[NAMES.index(f"total_share_{u}") for u in TERMS]].sum(axis=0)+ratio(stochastic,total)[0]-1),0)}
    for i,j,prod in gij:
        checks[f"orthogonality_{TERMS[i]}__{TERMS[j]}"] = abs(prod)
    for s,e in effects.items():
        term = TERMS[SUBSETS.index(s)]
        checks[f"mean_{term}"] = abs(spatial(e)[0])
        for axis in s:
            avg = np.broadcast_to(average(e,weights,[axis]),m.shape)
            checks[f"conditional_zero_{term}_over_{FACTORS[axis]}"] = np.max(abs(avg[0,active,:]),axis=0)
    checks["nonnegative_variance"] = np.maximum(0,-pieces.min(axis=(0,1)))
    for check, values in checks.items():
        tol = TOL * scale**(1 if check.startswith(("reconstruction","mean_","conditional_")) else 2)
        if check == "total_shares_sum_error":
            tol[:] = TOL
        assert np.all(values <= tol), (check,values,tol)
        records.extend(dict(response=r,check=check,residual=v,tolerance=t) for r,v,t in zip(RESPONSES,values,tol))
    return result, records


def row(scores_, **keys):
    return [dict(**keys, response=r, **dict(zip(NAMES, scores_[0,:,i]))) for i,r in enumerate(RESPONSES)]


def distributions():
    w = np.ones((3,10))/10
    edge = np.array([.5]+[1]*8+[.5])
    center = np.array([1,2,3,4,5,5,4,3,2,1])
    yield "uniform", w
    yield "half_endpoints", np.tile(edge/edge.sum(), (3,1))
    yield "central", np.tile(center/center.sum(),(3,1))
    for i,p in enumerate(FACTORS):
        for side, start in [("low",0),("high",5)]:
            region = w.copy()
            region[i] = 0
            region[i,start:start+5] = .2
            yield f"{p}_{side}",region


def finite(y, weights):
    n = len(y)
    m = y.mean(axis=0,keepdims=True)
    q = y.var(axis=0,ddof=1)
    mu, ef = components(m,weights)
    seed_mean, seed_ef = components(y,weights)
    half_a, half_ea = components(y[:n//2].mean(axis=0, keepdims=True),weights)
    half_b, half_eb = components(y[n//2:].mean(axis=0, keepdims=True),weights)
    grid_w = np.prod(np.stack(np.meshgrid(*weights,indexing="ij")),axis=0)
    dot = lambda x: (x * grid_w[...,None]).sum(axis=(0,1,2))
    records = []
    for term in ["parameter", *SUBSETS]:
        if term == "parameter":
            fit, sample = (m-mu)[0], y-seed_mean
            a,b = (y[:n//2].mean(axis=0,keepdims=True)-half_a)[0], (y[n//2:].mean(axis=0,keepdims=True)-half_b)[0]
            diag = 1-grid_w
            name=term
        else:
            fit, sample = ef[term][0], seed_ef[term]
            a,b = half_ea[term][0],half_eb[term][0]
            diag = np.prod(np.stack(np.meshgrid(*[(1-w if i in term else w) for i,w in enumerate(weights)],indexing="ij")),axis=0)
            name = TERMS[SUBSETS.index(term)]
        obs, paired, independent, cross = dot(fit**2), dot(sample.var(axis=0,ddof=1))/n, dot(q*diag[...,None])/n, dot(a*b)
        for i,r in enumerate(RESPONSES):
            records.append(dict(response=r,term=name,observed=obs[i],paired_bias=paired[i],
                                corrected_paired=obs[i]-paired[i],independent_bias=independent[i],
                                corrected_independent=obs[i]-independent[i],split_cross_product=cross[i]))
    return records


def bootstrap(y, weights):
    rng = np.random.default_rng(SEED)
    def calculate(counts):
        origin = y.mean(axis=0).ravel()
        flat = y.reshape(len(y),-1) - origin
        square = flat**2
        batch = []
        marginal = []
        for start in range(0,len(counts),40):
            freq = counts[start:start+40]/len(y)
            delta = freq@flat
            m = (delta+origin).reshape(-1,10,10,10,6)
            q = ((freq@square)-delta**2).reshape(m.shape)
            batch.append(scores(m,np.maximum(q,0),weights))
            marginal.append(np.stack([m.mean(axis=axes) for axes in [(2,3),(1,3),(1,2)]],axis=1))
        return np.concatenate(batch),np.concatenate(marginal)
    counts = rng.multinomial(len(y),np.full(len(y),1/len(y)),size=B)
    result, marginal = calculate(counts)
    np.testing.assert_array_equal(counts,np.random.default_rng(SEED).multinomial(len(y),np.full(len(y),1/len(y)),size=B))
    return result,marginal


def ranks(values):
    return 1+(values[...,None,:]>values[...,:,None]).sum(axis=-1)


def main(dest=OUT):
    global OUT
    OUT = dest
    started = time.perf_counter()
    y, info = load()
    m, q = y.mean(axis=0,keepdims=True), y.var(axis=0,keepdims=True)
    w = next(distributions())[1]
    main_result = scores(m,q,w)
    validation = []
    rows = row(main_result)
    direct = y.var(axis=(0,1,2,3))
    for i,r in enumerate(rows):
        r.update(direct_total=direct[i], empirical_residual=direct[i]-r["parameter"]-r["stochastic"])
    np.testing.assert_allclose(main_result[0,0],direct,rtol=TOL,atol=TOL)
    frame = pd.DataFrame(rows)
    save("total_variance_decomposition",frame[["response",*NAMES[:5],"direct_total","empirical_residual"]])
    save("functional_anova_variance_components",frame[["response","parameter",*NAMES[5:12]]])
    save("sensitivity_indices",frame[["response",*NAMES[12:],"stochastic_share"]])
    save("response_variable_comparison",frame)
    save("finite_replication_bias_estimates",finite(y,w))
    dist_rows, weight_rows = [],[]
    for label, weights in distributions():
        calc, checks = scores(m,q,weights,True)
        dist_rows.extend(row(calc,distribution=label))
        validation.extend(dict(distribution=label,**v) for v in checks)
        for g in GRID:
            weight_rows.append(dict(distribution=label,**coords(g),weight=np.prod(weights[np.arange(3),g])))
    save("decomposition_validation",validation)
    dist = pd.DataFrame(dist_rows)
    for kind,prefix in [("main","S_"),("total","ST_")]:
        for i,p in enumerate(FACTORS):
            values = dist[[prefix+x for x in FACTORS]].to_numpy()
            dist[f"{kind}_rank_{p}"] = np.where(np.isfinite(values).all(axis=1), ranks(values)[:,i], np.nan)
    save("input_distribution_weights",weight_rows)
    save("input_distribution_robustness",dist)
    save("parameter_subdomain_sensitivity",dist.iloc[18:])
    prefix_rows = []
    for n in (20,40,60,80,100):
        z=y[:n]
        est = z.mean(axis=0,keepdims=True)
        prefix = row(scores(est,z.var(axis=0,keepdims=True),w),n=n)
        for i,r in enumerate(prefix):
            r["condition_MAE_vs_100"] = abs(est-m)[...,i].mean()
        prefix_rows.extend(prefix)
    save("replication_count_sensitivity",prefix_rows)
    result, marginal = bootstrap(y,w)
    intervals, ranking, differences, draw_rows = [],[],[],[]
    for i,r in enumerate(RESPONSES):
        for j,key in enumerate(NAMES):
            v=result[:,j,i]
            lo,mid,hi=np.nanquantile(v,[.025,.5,.975]) if np.isfinite(v).any() else [np.nan]*3
            intervals.append(dict(response=r,metric=key,point=main_result[0,j,i],lower=lo,median=mid,upper=hi,defined=int(np.isfinite(v).sum())))
        draw = pd.DataFrame(result[:,:,i],columns=NAMES)
        draw.insert(0,"draw",np.arange(1,B+1))
        draw.insert(0,"response",r)
        for kind, offset in [("main",12),("total",19)]:
            values = result[:,offset:offset+3,i]
            point = main_result[0,offset:offset+3,i]
            valid = np.isfinite(values).all(axis=1)
            rr = ranks(values).astype(float)
            rr[~valid] = np.nan
            base = ranks(point)
            for j,p in enumerate(FACTORS):
                draw[f"{kind}_rank_{p}"]=rr[:,j]
                ranking.append(dict(response=r,index=kind,factor=p,point_rank=base[j],
                                    first=np.mean(rr[valid,j]==1),unique_first=np.mean((rr[valid,j]==1)&((rr[valid]==1).sum(axis=1)==1)),
                                    any_rank_change=np.mean(np.any(rr[valid]!=base,axis=1)),defined=int(valid.sum())))
            for j,k in itertools.combinations(range(3),2):
                d=values[valid,j]-values[valid,k]
                lo,mid,hi=np.quantile(d,[.025,.5,.975]) if len(d) else [np.nan]*3
                differences.append(dict(response=r,index=kind,first=FACTORS[j],second=FACTORS[k],
                                        point=point[j]-point[k],lower=lo,median=mid,upper=hi,
                                        reversal=np.mean(d*(point[j]-point[k])<0),ties=np.mean(d==0)))
        draw["ranking_differs_main_total"] = (draw.filter(regex="^main_rank").to_numpy()!=draw.filter(regex="^total_rank").to_numpy()).any(axis=1)
        draw_rows.append(draw)
    save("bootstrap_draws",pd.concat(draw_rows,ignore_index=True))
    save("bootstrap_confidence_intervals",intervals)
    save("parameter_ranking_stability",ranking)
    save("bootstrap_pairwise_differences",differences)
    surfaces(m,w,marginal)
    definitions = ["Step 600–799 arithmetic mean of defined end-of-update non-doll coal fuel share",
                   "Step 600–799 mean of sum of non-doll Human.num",
                   "Step 600–799 mean end-of-update non-doll actual coal procurement (v0.2 Annual_coal_production)",
                   "Replicate late coal share >= 0.10","Replicate late coal share >= 0.50","Replicate late coal share >= 0.80"]
    save("response_variable_inventory",[dict(response=r,source=(COLUMNS+3*[COLUMNS[0]])[i],
                                             definition=d,missing=0) for i,(r,d) in enumerate(zip(RESPONSES,definitions))])
    info.update({"analysis_version":"1.0","python":sys.version,"platform":platform.platform(),
                 "current_v02_source_sha256": {p:sha(ROOT / "Coal_Transition_ABM_Revision_v0_2" / p)
                                                for p in ("model.py","agents.py","params.py","stats.py","experiment_runner.py")},
                 "numpy":np.__version__,"pandas":pd.__version__,"blas_threads":1,"bootstrap_seed":SEED,"bootstrap_draws":B,
                 "tolerance":TOL,"elapsed_seconds":time.perf_counter()-started,"peak_rss":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    metadata("processing_environment.json",info)


def coords(g):
    return {p:round(LEVELS[k,i],3) for i,(p,k) in enumerate(zip(FACTORS,g))}


def surfaces(m,w,marginal):
    grand, ef = components(m,w)
    curves, pair, conditional, triple, local = [],[],[],[],[]
    for i,r in enumerate(RESPONSES):
        x=m[0,...,i]
        for j,p in enumerate(FACTORS):
            axis=np.moveaxis(x,j,0)
            a=axis.mean(axis=(1,2))
            d=np.diff(a)
            tol=TOL*max(1,abs(a).max())
            monotonic="constant" if max(abs(d))<=tol else "increasing" if min(d)>=-tol else "decreasing" if max(d)<=tol else "nonmonotonic"
            line=np.polyval(np.polyfit(LEVELS[:,j],a,1),LEVELS[:,j])
            lo,hi=np.quantile(marginal[:,j,:,i],[.025,.975],axis=0)
            for k,v in enumerate(a):
                curves.append(dict(response=r,factor=p,level=LEVELS[k,j],mean=v,deviation=v-grand[0,0,0,0,i],
                                   adjacent_change=d[k-1] if k else np.nan,minimum=min(a),maximum=max(a),
                                   monotonicity=monotonic,linear_fit_residual=v-line[k],
                                   max_abs_nonlinearity=max(abs(a-line)),context_min=axis[k].min(),context_max=axis[k].max(),
                                   bootstrap_lower=lo[k],bootstrap_upper=hi[k]))
            for g in GRID:
                if g[j]<9:
                    h=list(g)
                    h[j]+=1
                    delta=x[tuple(h)]-x[g]
                    step=LEVELS[h[j],j]-LEVELS[g[j],j]
                    local.append(dict(response=r,factor=p,**coords(g),next_level=LEVELS[h[j],j],difference=delta,
                                      per_input_unit=delta/step,per_full_range=delta*9))
        for j,k in SUBSETS[3:6]:
            s = (j,k)
            effect = ef[s].squeeze(axis=(0,next(a+1 for a in range(3) if a not in s)))[...,i]
            avg = x.mean(axis=next(a for a in range(3) if a not in s))
            for a,b in itertools.product(range(10),repeat=2):
                p,z=LEVELS[a,j],LEVELS[b,k]
                pair.append(dict(response=r,first=FACTORS[j],second=FACTORS[k],first_level=p,second_level=z,
                                 mean=avg[a,b],interaction=effect[a,b]))
                for f,c,l,v,a0,a1 in [(j,k,p,z,avg[0,b],avg[-1,b]),(k,j,z,p,avg[a,0],avg[a,-1])]:
                    conditional.append(dict(response=r,factor=FACTORS[f],given=FACTORS[c],level=l,given_level=v,
                                            mean=avg[a,b],endpoint_difference=a1-a0))
        effects=ef[(0,1,2)][0,...,i]
        rank=np.argsort(np.argsort(-abs(effects.ravel()),kind="stable"),kind="stable")+1
        for k,g in enumerate(GRID):
            triple.append(dict(response=r,**coords(g),interaction=effects[g],abs_rank=rank[k],
                               local_variance_share=ratio(effects[g]**2,(effects**2).sum())))
    for name,data in [("main_effect_curves",curves),("two_way_interaction_surfaces",pair),
                      ("conditional_effect_curves",conditional),("three_way_interaction_summary",triple),("local_finite_differences",local)]:
        save(name,data)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else OUT)
