"""Independently audit 800-step resource and population totals."""
import numpy as np
import pandas as pd

from run import CONDITIONS, GROUPS, HERE


def main():
    for g,(size,positions) in GROUPS.items():
        for c in CONDITIONS:
            p=HERE/"replicates"/g/c/"01"/"on"
            r=pd.read_csv(p/"series.csv",float_precision="round_trip")
            b=pd.read_csv(p/"bands.csv",float_precision="round_trip")
            m=pd.read_csv(p/"mines.csv",float_precision="round_trip")
            i=pd.read_csv(p/"initial.csv")
            assert len(r)==800 and r[["farm","forest","waste","desert","mine"]].sum(axis=1).eq(size**2).all()
            assert r.mine.iloc[:30].eq(0).all() and r.mine.iloc[30:].eq(len(positions)).all()
            assert r.residual.abs().le(r.tolerance).all() and (r.stock>=0).all() and (m.stock>=0).all()
            assert r.dolls.eq(0).all()
            assert np.array_equal(r.humans.diff().fillna(r.humans.iloc[0]-i.humans.sum()),r.births-r.deaths)
            assert np.allclose(m.groupby("Step").coal.sum().reindex(r.Step,fill_value=0),
                               r.activity_all_coal,atol=1e-9,rtol=0)
            bands=b.groupby("Step")
            for k,v in [("coal","activity_all_coal"),("wood","activity_all_wood"),("population","population")]:
                assert np.allclose(bands[k].sum(),r[v],atol=1e-9,rtol=0)
            assert bands.cells.sum().eq(size**2).all()
            share=r.activity_all_coal/(r.activity_all_coal+r.activity_all_wood).replace(0,np.nan)
            assert np.array_equal(r.activity_share,share,equal_nan=True)
            print(f"PASS {g} {c} 1")


if __name__=="__main__":
    main()
