import json
import lzma

import pytest

from self_summarization_agent.jsonl_io import append_jsonl, open_jsonl, rollout_path, write_jsonl


def test_resume_keeps_existing_format_and_rejects_ambiguity(tmp_path):
    plain = tmp_path / "iteration-00001.jsonl"
    compressed = tmp_path / "iteration-00001.jsonl.xz"
    assert rollout_path(plain) == compressed
    assert rollout_path(plain, compress=False) == plain
    append_jsonl(plain, {"query_id": "a"})
    assert rollout_path(plain) == plain
    plain.rename(tmp_path / "saved.jsonl")
    append_jsonl(compressed, {"query_id": "b"})
    assert rollout_path(plain, compress=False) == compressed
    append_jsonl(plain, {"query_id": "a"})
    with pytest.raises(ValueError, match="Ambiguous"):
        rollout_path(plain)


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.xz"])
def test_batch_replacement_and_append(tmp_path, suffix):
    path = tmp_path / ("raw" + suffix)
    rows = [{"text": "字\n" * 50000}, {"values": list(range(100000))}, {"last": True}]
    write_jsonl(path, iter(rows[:2]))
    append_jsonl(path, rows[-1])
    with open_jsonl(path, binary=True) as stream:
        assert [json.loads(line) for line in stream] == rows
    if suffix.endswith(".xz"):
        assert [json.loads(line) for line in lzma.decompress(path.read_bytes()).splitlines()] == rows
    write_jsonl(path, [])
    with open_jsonl(path) as stream:
        assert stream.read() == ""


def test_corrupt_or_truncated_append_cannot_hide_rows(tmp_path):
    path = tmp_path / "raw.jsonl.xz"
    append_jsonl(path, {"index": 0})
    prefix = path.read_bytes()
    append_jsonl(path, {"index": 1})
    data = path.read_bytes()
    path.write_bytes(data[:-1])
    with pytest.raises(EOFError), open_jsonl(path) as stream:
        list(stream)
    path.write_bytes(prefix + b"!" + data[len(prefix) + 1:])
    append_jsonl(path, {"index": 2})
    with pytest.raises(lzma.LZMAError), open_jsonl(path) as stream:
        list(stream)


def test_failed_batch_does_not_replace_existing_rows_or_leave_a_copy(tmp_path):
    path = tmp_path / "rollouts.jsonl.xz"
    append_jsonl(path, {"index": 0})
    before = path.read_bytes()
    with pytest.raises(TypeError):
        write_jsonl(path, [{"index": 1}, {"invalid": object()}])
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]
