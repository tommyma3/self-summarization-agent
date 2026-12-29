# Remote SWE-Smith with Docker and optional gVisor

Select a backend with `--set benchmark.sandbox_backend=...` on each invocation.

| Value | Runtime |
| --- | --- |
| `e2b` | Default RECAP E2B environment |
| `remote_docker` | Docker with gVisor (`runsc`), requires administrator registration |
| `remote_docker_runc` | Standard Docker (`runc`), shares the host kernel |

The two Docker modes have different collection profiles. Neither falls back to
the other. Use the standard Docker option only on a host where you accept the
isolation tradeoff for model-generated commands.

The collector starts one SSH process per live sandbox. A forced command on
the worker owns the Docker CLI. It accepts the image names in `images.json`
and limits runtime selection to `runsc` and `runc`. No Docker socket, host directory, SSH key
or network connection is passed to a sandbox.

The worker keeps the working container across summaries. RECAP hides the
repository history and runs tools as `swe-agent`. It seals the patch, closes
the working container and starts a fresh grader from the same Docker image ID.
Each container gets one CPU, 2 GiB RAM, a 512 PID limit and a 90-minute
lifetime. SSH disconnect triggers cleanup. A command timeout closes the
command runner's stdin and stops its process group. The collector treats
worker failures as infrastructure errors.

## Use a configured worker

Prepare the pinned [RECAP checkout and tasks](swe_smith.md#prepare-the-tasks).
The Docker backend does not need E2B credentials or templates. Use a new run
root when changing backends, and pass the override to each training invocation.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/artifacts/recap${PYTHONPATH:+:$PYTHONPATH}"
python -m self_summarization_agent.rollout_collection \
  --config configs/train/swe_smith.yaml --checkpoint "$MODEL_PATH" \
  --output artifacts/swe_smith/docker-trial.jsonl --judge-inline \
  --set benchmark.sandbox_backend=remote_docker_runc \
  --set collection.train_task_count=1 --set training.group_size=1
```

For the [iteration launcher](swe_smith.md#start-training), use
the same backend override as the trial command.

## Deploy or update the worker

On a Linux Docker host use a private directory such as `/scratch/myq/swe-smith`.
Copy the files in `scripts/swe_docker/` there with a normal deployment account,
along with the allowlist produced on the collector by running

```bash
python3 scripts/swe_docker/prepare.py < artifacts/swe_smith/tasks/train.jsonl \
  > artifacts/swe_smith/images.json
```

The allowlist contains image names only. Use the same trusted task file for
collection. Review changes before updating it. For gVisor, have the administrator follow the
[gVisor installation guide](https://gvisor.dev/docs/user_guide/install/)
to register `runsc` with Docker. On the host, run `./setup.sh runsc` for
gVisor or `./setup.sh runc` for standard Docker from the worker directory.
The script checks Docker, runs a test container, then builds the pandas and
pydicom images with RECAP's special preparation. Other images are pulled by their original names on
first use. Docker stores its layers in the daemon's data directory.

Use a dedicated Ed25519 key for the collector. Add its public key to the
worker account's `~/.ssh/authorized_keys` on one line with this prefix, adjusting
the absolute path if needed.

```text
restrict,command="/usr/bin/python3 -I /scratch/myq/swe-smith/worker.py" ssh-ed25519 PUBLIC_KEY swe-smith-worker
```

Keep the private key on the collector. Pin the host key after verifying its
fingerprint. The collector reads `~/.ssh/swe-smith/config` or the path in
`SWE_SSH_CONFIG`. An example entry follows.

```sshconfig
Host swe-worker
    HostName 10.26.1.106
    User myq
    IdentityFile ~/.ssh/swe-smith/worker
    IdentitiesOnly yes
    StrictHostKeyChecking yes
    UserKnownHostsFile ~/.ssh/swe-smith/known_hosts
    ConnectTimeout 10
```

The key authorizes starting containers and running commands as container
root for setup and grading. Protect it as a service credential. To revoke
access, remove that public key's line on the server. No listener or daemon
specific to the worker is required.
