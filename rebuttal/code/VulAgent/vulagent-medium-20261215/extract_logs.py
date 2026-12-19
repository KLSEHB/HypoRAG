from pathlib import Path
import tarfile,re
Path("logs_saved").mkdir(exist_ok=True)
with tarfile.open("supplement.tar") as t:
    for m in t.getmembers():
        if re.fullmatch(r'(?:low/)?logs/va(?:435|-retry)-[\d-]+\.log',m.name):
            Path("logs_saved",Path(m.name).name).write_bytes(t.extractfile(m).read())
assert len(list(Path("logs_saved").glob("*.log")))==7
