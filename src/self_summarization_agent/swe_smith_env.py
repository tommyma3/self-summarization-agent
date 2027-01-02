"""Terminal grading shared by the E2B and remote Docker SWE-Smith environments."""

from agent_system.envs.swe_agent import SweAgentServiceError
from agent_system.envs.swe_agent.env import SweAgentEnv


class SweSmithEnv(SweAgentEnv):
    async def _finish(self, observation, info, *, submitted, reason):
        # RECAP also calls this after executing the last permitted tool. Keep
        # its actual observation and call ID even when patch capture fails.
        try:
            return await super()._finish(observation, info, submitted=submitted, reason=reason)
        except SweAgentServiceError as error:
            if error.kind != "patch_too_large":
                raise
            self._finished = True
            info.update(
                failure_reason=error.kind,
                patch="",
                evaluation_stats=dict(success=False, passed_tests=0, total_tests=0, timed_out=False),
            )
            return observation, 0.0, True, info
