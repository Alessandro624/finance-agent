"""Only resume may repair an interrupted final write."""

import json
import tempfile
import warnings


def read_trace(path, *, resume=False):
    """Read validated records. Only resume mode repairs an incomplete final write and saves its bytes."""
    data = path.read_bytes()
    rows = []
    offset = 0

    for line in data.splitlines(keepends=True):
        if line.strip():
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError) as exc:
                if line.endswith(b"\n") or offset + len(line) != len(data):
                    raise ValueError(f"Corrupt trace {path} at byte {offset}") from exc

                if resume:
                    with tempfile.NamedTemporaryFile(
                        dir=path.parent, prefix=path.name + ".", suffix=".bak", delete=False
                    ) as backup:
                        backup.write(line)

                    with path.open("r+b") as stream:
                        stream.truncate(offset)

                    warnings.warn(f"Interrupted final record saved to {backup.name}")
                else:
                    warnings.warn(f"Ignoring incomplete last record in {path}")

                return rows

            if not isinstance(row, dict) or not {"qid", "exp", "seed"} <= row.keys():
                raise ValueError(f"Invalid record in {path} at byte {offset}")

            rows.append(row)

        offset += len(line)

    if resume and data and not data.endswith(b"\n"):
        with path.open("ab") as stream:
            stream.write(b"\n")

    return rows
