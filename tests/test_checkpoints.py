from pathlib import Path

from self_summarization_agent.checkpoints import (
    advance_latest_checkpoint,
    is_vllm_loadable_checkpoint,
    mark_checkpoint_complete,
    resolve_latest_checkpoint,
)


def write_fake_checkpoint(path: Path) -> None:
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}", encoding="utf-8")
    (path / "model.safetensors").write_text("weights", encoding="utf-8")
    mark_checkpoint_complete(path)


def test_latest_checkpoint_advances_only_for_complete_loadable_checkpoint(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoints" / "step-00001"
    write_fake_checkpoint(checkpoint)

    advanced = advance_latest_checkpoint(tmp_path, checkpoint)

    assert advanced.checkpoint_id == "step-00001"
    assert resolve_latest_checkpoint(tmp_path).path == checkpoint.resolve()
    assert is_vllm_loadable_checkpoint(checkpoint)


def test_latest_checkpoint_rejects_partial_checkpoint(tmp_path: Path) -> None:
    partial = tmp_path / "checkpoints" / "partial"
    partial.mkdir(parents=True)
    (partial / "config.json").write_text("{}", encoding="utf-8")

    try:
        advance_latest_checkpoint(tmp_path, partial)
    except ValueError as exc:
        assert "not complete or vLLM-loadable" in str(exc)
    else:
        raise AssertionError("Expected partial checkpoint to be rejected")


def test_hf_export_shares_files_after_checkpoint_promotion(tmp_path: Path) -> None:
    from self_summarization_agent.verl_ray_trainer import _promote_huggingface_checkpoint

    staged = tmp_path / ".iteration-00001.incomplete"
    hf = staged / "huggingface"
    (hf / "assets").mkdir(parents=True)
    files = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
             "config.json", "model.safetensors.index.json", "assets/tokenizer.json"]
    for name in files:
        (hf / name).write_text(name)
    (staged / "optim_world_size_1_rank_0.pt").write_bytes(b"optimizer")
    _promote_huggingface_checkpoint(staged)
    mark_checkpoint_complete(staged)
    published = staged.rename(tmp_path / "iteration-00001")
    assert is_vllm_loadable_checkpoint(published)
    for name in files:
        assert (published / name).samefile(published / "huggingface" / name)
    assert (published / "optim_world_size_1_rank_0.pt").read_bytes() == b"optimizer"


def test_hf_export_falls_back_when_hardlinks_are_unsupported(tmp_path: Path, monkeypatch) -> None:
    import errno
    import os
    from self_summarization_agent.verl_ray_trainer import _promote_huggingface_checkpoint

    def unsupported(*args):
        raise OSError(errno.EOPNOTSUPP, "hardlinks unsupported")

    monkeypatch.setattr(os, "link", unsupported)
    hf = tmp_path / "huggingface"
    hf.mkdir()
    (hf / "model.safetensors").write_bytes(b"weights")
    _promote_huggingface_checkpoint(tmp_path)
    assert (tmp_path / "model.safetensors").read_bytes() == b"weights"
