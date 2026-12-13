"""Restart completed stages, replay the analysis, and verify the release archive."""
import fcntl
from hashlib import file_digest
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
ARCHIVE=ROOT/'figure7_statistical_analysis_review_package.zip'
STATE=OUT/'.checkpoints'
SCRIPTS=['analyze.py','planning.py','timeseries.py','plots.py']
INPUT_DIR='figure7_data_integration'
MODEL_DIR='Coal_Transition_ABM_Revision_v0_2'
EXTERNAL_OUTPUTS={
    'planning.py':('legacy_comparison','proposed_'),
    'timeseries.py':('selected_timeseries_',),
    'plots.py':('contour_interpolation_sensitivity','representative_distribution_plot_data'),
}

def sha(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()

def matches(pairs,base):
    return all((base/name).is_file() and sha(base/name)==h for name,h in pairs.items())

def atomic_text(path,s):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(s)
    tmp.replace(path)

def emit(s):
    print(s,flush=True)
    with (OUT/'execution.log').open('a') as f:
        f.write(s+'\n')

def outputs(stage,base):
    derived=list(base.glob('*.csv'))
    prefixes=EXTERNAL_OUTPUTS.get(stage)
    if prefixes:
        derived=[p for p in derived if p.name.startswith(prefixes)]
    else:
        exclude=tuple(p for group in EXTERNAL_OUTPUTS.values() for p in group)
        derived=[p for p in derived if not p.name.startswith(exclude)]
    if stage=='analyze.py':
        derived.append(base/'analysis_environment.json')
    if stage=='plots.py':
        derived+=list((base/'figures').glob('*.*'))
    return sorted(derived)

def run(stage,base,replay=False):
    start=perf_counter()
    env=dict(os.environ)
    # Fixed PDF metadata to permit deterministic comparison across invocations.
    env['SOURCE_DATE_EPOCH']='1796256000'
    result=subprocess.run([sys.executable,str(base/stage)],text=True,capture_output=True,env=env)
    if result.returncode:
        emit(result.stdout+result.stderr)
        result.check_returncode()
    emit(f'{stage} {"replay" if replay else "completed"} in {perf_counter()-start:.2f}s\n'+result.stdout.strip())

def inputs():
    integration=ROOT/INPUT_DIR
    paths=[OUT/'workflow.py',*[OUT/p for p in SCRIPTS]]
    paths += [integration/p for p in ['figure7_replicate_summary.csv','figure7_condition_summary.csv',
        'replicate_manifest.csv','SHA256SUMS.txt','data_dictionary.csv']]
    paths += [ROOT/MODEL_DIR/p for p in ['figure7_integrated_analysis_800/condition_summary.csv','coal_transition_abm-main/data/Figure7_data.csv']]
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}

def stages(fingerprint):
    for script in SCRIPTS:
        path=STATE/(script+'.json')
        previous=json.loads(path.read_text()) if path.exists() else {}
        if previous.get('fingerprint')==fingerprint and matches(previous['outputs'],OUT):
            print(f'{script} checkpoint',flush=True)
            continue
        run(script,OUT)
        files={str(p.relative_to(OUT)):sha(p) for p in outputs(script,OUT)}
        atomic_text(path,json.dumps(dict(fingerprint=fingerprint,outputs=files),indent=2))

def replay(fingerprint):
    stamp=STATE/'replay.json'
    replay_csvs={p.name:sha(p) for p in OUT.glob('*.csv')}
    figures={f'figures/{p.name}':sha(p) for p in (OUT/'figures').glob('*.*')}
    stamp_data=dict(fingerprint=fingerprint,checked=replay_csvs | figures)
    if stamp.exists() and json.loads(stamp.read_text())==stamp_data:
        print('Reproduction checkpoint',flush=True)
        return
    with tempfile.TemporaryDirectory(prefix='f7002-replay-') as temp:
        root=Path(temp)
        target=root/OUT.name
        target.mkdir()
        for name in [INPUT_DIR,MODEL_DIR]:
            (root/name).symlink_to(ROOT/name,target_is_directory=True)
        for script in SCRIPTS:
            shutil.copy2(OUT/script,target/script)
            run(script,target,replay=True)
        assert {p.name for p in target.glob('*.csv')}==set(replay_csvs)
        assert matches(replay_csvs | figures,target),[p for p,h in (replay_csvs|figures).items()
                                                     if not (target/p).exists() or sha(target/p)!=h]
    emit(f'Reproduction passed: {len(replay_csvs)} CSV files and {len(figures)} figure files match byte for byte.')
    atomic_text(stamp,json.dumps(stamp_data,indent=2))

def packaging():
    if not (OUT/'management_update_F7_002.md').exists():
        return
    files=sorted(p for p in OUT.iterdir() if p.is_file() and p.suffix in
                 {'.csv','.json','.md','.py','.sh','.log'})
    files+=sorted(p for p in (OUT/'figures').iterdir() if p.suffix in {'.pdf','.png'})
    relative={p.relative_to(OUT).as_posix():sha(p) for p in files}
    checks=OUT/'SHA256SUMS.txt'
    atomic_text(checks,''.join(f'{h}  {p}\n' for p,h in relative.items()))
    relative[checks.name]=sha(checks)
    fd,tmp=tempfile.mkstemp(prefix='.f7002-',suffix='.zip',dir=ROOT)
    os.close(fd)
    try:
        with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
            for name in relative:
                z.write(OUT/name,f'{OUT.name}/{name}')
        with ZipFile(tmp) as z:
            assert z.testzip() is None
            assert set(z.namelist())=={f'{OUT.name}/{name}' for name in relative}
            for name,h in relative.items():
                with z.open(f'{OUT.name}/{name}') as f:
                    assert file_digest(f,'sha256').hexdigest()==h==sha(OUT/name),name
        path=Path(tmp)
        path.replace(ARCHIVE)
        atomic_text(OUT/'package_verification.txt',f'CRC passed\n{len(relative)} member SHA-256 matches\n{sha(ARCHIVE)}  {ARCHIVE.name}\n')
        print(f'ZIP verified: {len(relative)} files; {ARCHIVE.stat().st_size:,} bytes',flush=True)
    finally:
        Path(tmp).unlink(missing_ok=True)

def main():
    STATE.mkdir(exist_ok=True)
    with (STATE/'run.lock').open('a') as lock, tempfile.TemporaryDirectory(prefix='f7002-mpl-') as cache:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        os.environ.setdefault('MPLCONFIGDIR',cache)
        os.environ.setdefault('XDG_CACHE_HOME',cache)
        fingerprint=inputs()
        stages(fingerprint)
        replay(fingerprint)
        packaging()

if __name__=='__main__':
    main()
