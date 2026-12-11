"""Save completed runs and prepared datasets without publishing partial JSON."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_json(path: Path, data, indent=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False, indent=indent)
            stream.write("\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
