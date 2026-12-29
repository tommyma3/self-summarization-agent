"""Streaming JSON Lines storage for plain and XZ-compressed artifacts."""
from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager
import io
import json
import lzma
from pathlib import Path
from typing import Any, BinaryIO


def rollout_path(plain: Path, *, compress: bool = True) -> Path:
    """Keep an existing artifact's format on resume, even across config changes."""
    compressed = plain.with_name(plain.name + ".xz")
    if plain.exists():
        if compressed.exists():
            raise ValueError(f"Ambiguous rollout artifacts: both {plain} and {compressed} exist")
        return plain
    return compressed if compress or compressed.exists() else plain


def plain_path(path: str | Path) -> Path:
    """Base the names of reports and trial directories on the logical JSONL name."""
    path = Path(path)
    return path.with_suffix("") if path.suffix == ".xz" else path


class _XZReader(io.RawIOBase):
    """Read concatenated streams strictly. lzma.open can silently treat a
    corrupt later stream as trailing garbage, hiding all subsequent rows.
    """

    def __init__(self, source: BinaryIO):
        self.source = source
        self.decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ)

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        while buffer:
            data = b""
            if self.decoder.eof:
                data = self.decoder.unused_data or self.source.read(65536)
                if not data:
                    return 0
                self.decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ)
            elif self.decoder.needs_input:
                data = self.source.read(65536)
                if not data:
                    raise EOFError(f"Truncated XZ stream in {self.source.name}")
            chunk = self.decoder.decompress(data, max_length=len(buffer))
            if chunk:
                buffer[:len(chunk)] = chunk
                return len(chunk)
        return 0


@contextmanager
def open_jsonl(path: str | Path, *, binary: bool = False):
    path = Path(path)
    with path.open("rb") as source:
        stream = io.BufferedReader(_XZReader(source), 65536) if path.suffix == ".xz" else source
        with stream if binary else io.TextIOWrapper(stream, encoding="utf-8") as handle:
            yield handle


def load_rollout_rows(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open_jsonl(path) as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid rollout JSON on line {line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Rollout row {line_number} must be a JSON object")
            rows.append(row)
    return rows


def _encode_row(payload: Any, *, compress: bool) -> bytes:
    # Each row is an independent, checksummed XZ stream. Concatenation is part
    # of the XZ format, so appends never have to reopen or rewrite a prior row.
    separators = (",", ":") if compress else None
    data = (json.dumps(payload, ensure_ascii=False, separators=separators) + "\n").encode("utf-8")
    return lzma.compress(data, preset=1) if compress else data


def append_jsonl(path: str | Path, payload: Any) -> None:
    path = Path(path)
    data = _encode_row(payload, compress=path.suffix == ".xz")
    with path.open("ab") as stream:
        stream.write(data)


def write_jsonl(path: Path, rows: Iterable[Any]) -> None:
    """Publish a complete batch without materializing a second copy in memory."""
    temporary = path.with_name(path.name + ".tmp")
    compress = path.suffix == ".xz"
    try:
        with temporary.open("wb") as stream:
            for row in rows:
                stream.write(_encode_row(row, compress=compress))
            if compress and not stream.tell():
                stream.write(lzma.compress(b"", preset=1))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
