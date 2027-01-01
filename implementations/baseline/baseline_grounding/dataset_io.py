from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


@contextmanager
def atomic_file(path, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "wb" if binary else "w"
    options = {} if binary else {"encoding": "utf-8"}
    with NamedTemporaryFile(mode, dir=path.parent, delete=False, **options) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_json(path, value):
    with atomic_file(path) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def stable_hash(*parts):
    payload = json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()
