"""Isolated actor capacity probe or validated replay of a production update."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import time


def replay(args, cfg):
    """Run the normal minibatch loop in isolation. Never write actor weights."""
    from dataclasses import replace
    from importlib.metadata import version
    import subprocess

    from self_summarization_agent.checkpoints import checkpoint_id_from_path
    from self_summarization_agent.segment_returns import ordered_rollout_chains
    from self_summarization_agent.separate_value import (
        CRITIC_DIR, load_advantages, source_critic_identity, validate_resume_checkpoint,
    )
    from self_summarization_agent.train_step import _load_rollout_rows, samples_from_rollout_rows
    from self_summarization_agent.train_grpo import group_samples_by_query
    from self_summarization_agent.verl_ray_trainer import VerlRayPolicyTrainer

    if cfg.benchmark.name not in {"browsecomp", "swe_smith"} or cfg.training.advantage_estimator not in {
        "group_relative", "hierarchical_gae_value"
    } or cfg.training.segment_correction_rms_ratio:
        raise ValueError("Replay supports GRPO and hierarchical GAE")
    checkpoint = args.checkpoint.resolve(strict=True)
    behavior = checkpoint_id_from_path(checkpoint)
    rows = _load_rollout_rows(args.rollouts)
    groups = {}
    for row in rows:
        if Path(row["policy_checkpoint_path"]).resolve() != checkpoint:
            raise ValueError("Replay row refers to another behavior checkpoint")
        groups.setdefault(row["query_id"], []).append(row["rollout_index"])
    if not groups or any(sorted(indices) != list(range(cfg.training.group_size)) for indices in groups.values()):
        raise ValueError("Replay requires complete rollout groups")
    samples = samples_from_rollout_rows(
        rows, expected_checkpoint_id=behavior, reward_profile=cfg.benchmark.reward_profile,
        train_compaction_tokens=cfg.training.train_compaction_tokens,
        retain_critic_only_states=cfg.training.value.enabled,
    )
    grouped = group_samples_by_query(samples)
    advantages = None
    if args.advantages:
        value = cfg.training.value
        resumed = validate_resume_checkpoint(checkpoint)
        identity = source_critic_identity(checkpoint / CRITIC_DIR if resumed else value.model_path, resume=resumed)
        chains = ordered_rollout_chains(rows, samples, value.reward_profile)
        advantages, _ = load_advantages(
            args.advantages, samples, behavior, value, estimator=cfg.training.advantage_estimator,
            chains=chains, source_identity=identity,
        )
    del rows
    report = dict(kind="actor_replay", config=args.config, overrides=args.overrides, checkpoint=str(checkpoint),
                  rollouts=str(args.rollouts), intervals=len(samples), groups=len(groups),
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  versions={key: version(key) for key in ("torch", "transformers", "verl", "ray")},
                  steps=[], status="initializing")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    import ray
    try:
        started = time.monotonic()
        trainer = VerlRayPolicyTrainer(replace(cfg.model, model_path=str(checkpoint)), cfg.training, behavior)
        report["initialization_seconds"] = time.monotonic() - started
        workers = trainer._worker_group.worker_group
        workers.actor_probe()
        report["status"] = "running"
        for repeat in range(args.repeats):
            started = time.monotonic()
            metrics = trainer.step(grouped, fixed_advantages=advantages)
            elapsed = time.monotonic() - started
            if metrics.optimizer_step_count < 1 or not math.isfinite(metrics.loss):
                raise RuntimeError("Invalid replay update")
            report["steps"].append(dict(
                repeat=repeat, seconds=elapsed, loss=metrics.loss, kl=metrics.mean_policy_kl,
                clip_fraction=metrics.clip_fraction, optimizer_steps=metrics.optimizer_step_count,
                profiled=bool(args.trace_dir and repeat == 1),
                per_rank=workers.actor_probe(str(args.trace_dir) if args.trace_dir and repeat == 0 else None),
                metrics=metrics.extra_metrics,
            ))
            args.output.write_text(json.dumps(report, indent=2))
        report["status"] = "passed"
    except BaseException as exc:
        report.update(status="failed", error=repr(exc))
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2))
        ray.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/train/no_compaction_loss.yaml')
    parser.add_argument('--set', action='append', default=[], dest='overrides')
    parser.add_argument('--rollouts', type=Path, help="Replay cached training JSONL with the production trainer")
    parser.add_argument('--checkpoint', type=Path, help="Behavior checkpoint for replay")
    parser.add_argument('--advantages', type=Path, help="Matching fitted advantage artifact for separate critics")
    parser.add_argument('--trace-dir', type=Path, help="Profile the second replay update on all ranks")
    parser.add_argument('--length', type=int, default=65536)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output file')
    if args.length < 4 or args.repeats < 1:
        parser.error('length must be >= 4 and repeats >= 1')

    from self_summarization_agent.config import load_train_config, parse_cli_overrides
    cfg = load_train_config(args.config, parse_cli_overrides(args.overrides))
    if args.trace_dir:
        if not args.rollouts or args.repeats < 2:
            parser.error("--trace-dir requires at least two replay updates")
        args.trace_dir = args.trace_dir.resolve()
        args.trace_dir.mkdir(parents=True, exist_ok=False)
    if args.rollouts:
        if not args.checkpoint or cfg.training.value.separate != bool(args.advantages):
            parser.error("Replay requires --checkpoint and, for separate critics only, --advantages")
        return replay(args, cfg)
    if args.checkpoint or args.advantages or cfg.training.value.enabled:
        parser.error("Use --rollouts for production value training or checkpoint replay")

    import ray
    import torch
    from omegaconf import OmegaConf
    from verl.single_controller.base.decorator import Dispatch, register
    from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
    from self_summarization_agent.trajectory import RLSample
    from self_summarization_agent.verl_interval_worker import IntervalActorRolloutRefWorker
    from self_summarization_agent.verl_ray_trainer import (
        build_verl_actor_dataproto, build_verl_fsdp_worker_config, _extract_worker_metrics,
    )

    class ProbeWorker(IntervalActorRolloutRefWorker):
        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def probe_memory(self, reset=False):
            from self_summarization_agent.qwen_interval_attention import reset_interval_probe
            torch.cuda.synchronize()
            result = dict(rank=torch.distributed.get_rank(), interval_work=reset_interval_probe(),
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                allocated_gib=torch.cuda.memory_allocated() / 2**30)
            if reset:
                torch.cuda.reset_peak_memory_stats()
            return result

    train = cfg.training
    if train.verl.fsdp.ulysses_sequence_parallel_size != 4:
        parser.error("Single-sequence capacity mode requires four-way Ulysses. Use --rollouts for other layouts.")
    train.max_sequence_length = args.length
    train.minibatch_size = 1
    train.update_epochs = 1
    train.verl.fsdp.ppo_max_token_len_per_gpu = math.ceil(args.length / 4)
    train.verl.fsdp.log_prob_max_token_len_per_gpu = math.ceil(args.length / 4)
    train.verl.fsdp.use_torch_compile = False
    train.verl.fsdp.ppo_micro_batch_size_per_gpu = 1
    worker_config = build_verl_fsdp_worker_config(cfg.model, train)
    report = dict(kind='synthetic_actor_capacity_probe', full_input_tokens=args.length,
        shifted_training_tokens=args.length-1, model=cfg.model.model_path,
        world_size=4, sequence_parallel_size=4, dtype=cfg.model.dtype,
        activation_checkpointing=train.activation_checkpointing,
        param_offload=train.verl.fsdp.param_offload,
        optimizer_offload=train.verl.fsdp.optimizer_offload,
        worker_config=worker_config, steps=[], status='initializing')
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(report, indent=2))

    save()
    started = time.monotonic()
    try:
        ray.init(address='local', namespace=f'actor-capacity-{os.getpid()}',
            num_cpus=12, num_gpus=4, include_dashboard=False,
            object_store_memory=1024**3,
            runtime_env={'env_vars': {
                'PYTHONPATH': str(Path.cwd() / 'src') + ':' + str(Path.cwd()),
                'PYTORCH_ALLOC_CONF': 'expandable_segments:True',
                'OMP_NUM_THREADS': '4',
                'RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO': '0',
            }})
        pool = RayResourcePool(process_on_nodes=[4], use_gpu=True, max_colocate_count=1,
            name_prefix=f'capacity-{os.getpid()}')
        workers = RayWorkerGroup(resource_pool=pool,
            ray_cls_with_init=RayClassWithInitArgs(ray.remote(ProbeWorker),
                config=OmegaConf.create(worker_config), role='actor'),
            name_prefix=f'capacity-{os.getpid()}')
        workers.init_model()
        report['initialization_seconds'] = time.monotonic() - started
        report['initial_memory'] = workers.probe_memory(reset=True)
        report['status'] = 'running'
        save()
        rng = random.Random(20261117)
        tokens = [rng.randrange(100, 200000) for _ in range(args.length)]
        sample = RLSample(query_id='synthetic-capacity', turn_id='synthetic-interval',
            prompt='', completion='', reward=1., trainable_kind='synthetic_probe',
            input_ids=tokens[:-1], labels=tokens[1:],
            completion_mask=[True] * (args.length-1),
            reference_logprob=-math.log(248320),
            reference_logprobs=[-math.log(248320)] * (args.length-1))
        for step in range(args.repeats):
            batch = build_verl_actor_dataproto([sample], [1.],
                checkpoint_id='synthetic-only', max_sequence_length=args.length)
            batch.meta_info.update(mini_batch_size=1, global_batch_size=1,
                epochs=1, seed=42, query_count=1, contributing_sample_count=1)
            tick = time.monotonic()
            metrics = _extract_worker_metrics(workers.update_actor(batch.to_tensordict()))
            memory = workers.probe_memory(reset=True)
            row = dict(step=step+1, seconds=time.monotonic()-tick,
                metrics=metrics, per_rank_memory=memory)
            report['steps'].append(row)
            save()
            print(json.dumps(row), flush=True)
            for key in ('loss', 'grad_norm', 'actor/pg_loss'):
                if key not in metrics or not math.isfinite(metrics[key]):
                    raise RuntimeError(f'Missing or nonfinite {key}: {metrics}')
            if metrics['grad_norm'] <= 0:
                raise RuntimeError('No nonzero gradient was measured')
        report['status'] = 'passed'
    except BaseException as exc:
        report['status'] = 'failed'
        report['error'] = repr(exc)
        raise
    finally:
        report['total_seconds'] = time.monotonic()-started
        save()
        ray.shutdown()


if __name__ == '__main__':
    main()
