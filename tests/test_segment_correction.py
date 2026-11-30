import pytest

from self_summarization_agent.segment_correction import correct_grpo_batch
from self_summarization_agent.trainer import _prepare_policy_batch
from self_summarization_agent.trajectory import RLSample


@pytest.mark.parametrize("ratio", [0, 0.25])
def test_post_compaction_correction_preserves_grpo_groups_and_masks(ratio):
    def sample(rollout, interval, reward, mask):
        return RLSample("q", str(interval), "", "", reward, "trajectory", rollout_id=rollout,
                        state_kind="initial" if interval == 1 else "post_compaction", completion_mask=mask)

    samples = [sample("direct", 1, 1, [True]), sample("research", 1, 0.9, [True]),
               sample("research", 2, 0.9, [True, False]), sample("bad_summary", 1, 0, [False])]
    batch = _prepare_policy_batch({"q": samples}, include_zero_advantage=True)
    original = list(batch.advantages)
    metrics = correct_grpo_batch(batch, {("direct", "1"): 0.6, ("research", "1"): 0.6,
                                          ("research", "2"): 0.9}, ratio)
    expected = original.copy()
    expected[2] -= ratio * abs(original[2])
    assert batch.advantages == pytest.approx(expected)
    assert [a for _, a in batch.contributing] == pytest.approx(expected[:3])
    assert samples[2].completion_mask == [True, False]
    assert metrics["correction/intervals"] == 1


def test_no_compaction_has_no_correction():
    sample = RLSample("q", "1", "", "", 1, "trajectory", rollout_id="direct",
                      state_kind="initial", completion_mask=[True])
    batch = _prepare_policy_batch({"q": [sample]}, include_zero_advantage=True)
    metrics = correct_grpo_batch(batch, {("direct", "1"): 0.8}, 0.25)
    assert batch.advantages == [0.0]
    assert metrics["correction/applied_rms"] == 0
