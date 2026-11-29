"""Attach verifier outcomes and broadcast one terminal reward per rollout."""
from copy import deepcopy
import math

from self_summarization_agent.rewards import (
    BINARY_REWARD, MALFORMED_STATUSES, is_penalized_runtime_status, reward_bounds, trainable_turn_ids_from_records,
)
from self_summarization_agent.trajectory import extract_trainable_samples


def apply_verifier_reward(row, *, reward_profile=BINARY_REWARD):
    row = deepcopy(row)
    failure_reward, _ = reward_bounds(reward_profile)
    row["reward_profile"] = reward_profile
    verifier = row.get("benchmark_verifier") or {}
    raw_reward = (verifier.get("rewards") or {}).get("reward")
    valid_reward = (isinstance(raw_reward, (int, float)) and not isinstance(raw_reward, bool)
                    and math.isfinite(raw_reward) and raw_reward in (0, 1))
    status = row.get("status")
    infra = bool(verifier.get("exception")) or status == "infrastructure_error"
    if status == "overlong":
        reward, outcome, infra = failure_reward, "overlong", False
    elif infra or (raw_reward is not None and not valid_reward):
        reward, outcome, infra = None, "infrastructure_error", True
    elif status in MALFORMED_STATUSES:
        reward = float(raw_reward) if valid_reward else failure_reward
        outcome = "correct_answer" if reward else status
    elif is_penalized_runtime_status(status):
        reward, outcome = failure_reward, status
    elif valid_reward:
        reward = float(raw_reward)
        outcome = "correct_answer" if reward else "wrong_answer"
    else:
        reward, outcome, infra = None, "infrastructure_error", True
    row["benchmark_passed"] = valid_reward and raw_reward == 1 and not infra and outcome != "overlong"
    row["training_eligible"] = reward is not None
    row["turn_rewards"] = ({turn_id: reward for turn_id in
                            trainable_turn_ids_from_records(row["trajectory_records"])}
                           if reward is not None else {})
    row["judge"] = dict(outcome=outcome, judge_prompt=None, judge_response=None,
                        parse_error=infra, source="tmux-pytest" if row.get("swe_metadata", {}).get("verifier_mode") == "tmux-pytest" else "harbor-verifier", raw_reward=raw_reward,
                        rollout_index=row.get("rollout_index"))
    row["trainable_sample_count"] = len(extract_trainable_samples(
        row["trajectory_records"], row["turn_rewards"],
        rollout_id=f"{row['query_id']}:{row['rollout_index']}")) if reward is not None else 0
    return row
