"""Read the model source from local and OCTOPUS archives without extracting."""
from io import BytesIO
from zipfile import ZipFile

from run import BASE, FIX, SOURCES, save, sha

names = (*SOURCES, "run_worker.py", "experiment_runner.py", "run_baseline.py", "requirements.txt")
rows = []
containers = []


def add(origin, name, data):
    filename = name.rsplit("/", 1)[-1]
    rows.append(dict(origin=origin, member=name, sha256=sha(data),
                     identical_to_local=data == (BASE / filename).read_bytes(),
                     missing_call_lines=" ".join(
                         str(i) for i, line in enumerate(data.splitlines(), 1)
                         if line.strip() == b"a.update_attribute"
                     )))


def archive_rows(archive, origin, prefix=""):
    for name in archive.namelist():
        if name.startswith(prefix) and name.rsplit("/", 1)[-1] in names:
            add(origin, name, archive.read(name))


for directory in (BASE, FIX):
    for name in names:
        add(directory.name, name, (directory / name).read_bytes())
path = BASE / "OCTOPUS_results/Additional_100runs/OCTOPUS_additional_100runs_records_20261203.zip"
containers.append(dict(container=str(path.relative_to(BASE)), sha256=sha(path.read_bytes())))
with ZipFile(path) as outer:
    archive_rows(outer, str(path.relative_to(BASE)), "source_snapshot/")
    for member in outer.namelist():
        if member.startswith("historical_archives/") and member.endswith(".zip"):
            data = outer.read(member)
            containers.append(dict(container=member, sha256=sha(data)))
            with ZipFile(BytesIO(data)) as nested:
                archive_rows(nested, member)
save("archive_container_hashes.csv", containers)
save("model_hash_manifest.csv", rows)
assert all((FIX / name).read_bytes() == (BASE / name).read_bytes()
           for name in names if name != "agents.py")
assert (FIX / "agents.py").read_bytes() == (BASE / "agents.py").read_bytes().replace(
    b"                    a.update_attribute\n", b"                    a.update_attribute()\n", 1)
