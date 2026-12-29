"""Common actor entry point for token-preserving hybrid-model training."""
from verl.single_controller.base.decorator import Dispatch, register
from verl.workers.engine_workers import ActorRolloutRefWorker

from self_summarization_agent.qwen_interval_attention import install_qwen_interval_attention


class IntervalActorRolloutRefWorker(ActorRolloutRefWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        install_qwen_interval_attention(
            reuse_boundaries=self.config.get("reuse_interval_boundaries", False),
            shard_recurrent_heads=self.config.get("shard_recurrent_heads", False),
        )
        super().init_model()
        if self.config.get("sparse_policy_head", False):
            from self_summarization_agent.sparse_policy_head import install_sparse_policy_head
            install_sparse_policy_head(self.actor.engine)
        if self.config.get("zero_advantage_forward_only", False):
            from self_summarization_agent.zero_advantage import install_zero_advantage_forward_only
            install_zero_advantage_forward_only(self.actor.engine)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def actor_probe(self, trace_dir=None):
        """Read and reset counters only at isolated replay boundaries."""
        import torch
        from self_summarization_agent.qwen_interval_attention import reset_interval_probe

        torch.cuda.synchronize()
        if getattr(self, "_actor_profiler", None) is not None:
            self._actor_profiler.stop()
            self._actor_profiler.export_chrome_trace(self._trace_file)
            self._actor_profiler = None
        if trace_dir:
            from pathlib import Path
            self._trace_file = str(Path(trace_dir) / f"rank-{torch.distributed.get_rank()}.json.gz")
            self._actor_profiler = torch.profiler.profile()
            self._actor_profiler.start()
        result = dict(rank=torch.distributed.get_rank(), interval_work=reset_interval_probe(),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
        torch.cuda.reset_peak_memory_stats()
        return result
