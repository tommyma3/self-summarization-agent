"""Forced SSH command. Own exactly one network-disabled container."""
import asyncio
import base64
import json
import os
from pathlib import Path
import re
import sys
import uuid

ROOT = Path(__file__).resolve().parent
RUNNER = (ROOT / "command.py").read_text()
UPLOADS = {"/opt/swe_agent_editor.py", "/tmp/swe-agent.patch"}


async def docker(*args, data=b"", timeout=60):
    proc = await asyncio.create_subprocess_exec(
        "docker", *args, stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(data), timeout)
    except BaseException:
        if proc.returncode is None:
            proc.kill()
        await proc.wait()
        raise
    if proc.returncode:
        raise RuntimeError(stderr[-2000:].decode(errors="replace"))
    return stdout.decode().strip()


async def resolve(image, expected):
    images = json.loads((ROOT / "images.json").read_text())
    tag = images[image]
    try:
        digest = await docker("image", "inspect", "--format={{.Id}}", tag)
    except RuntimeError:
        if expected or tag != image:
            raise
        await docker("pull", tag, timeout=900)
        digest = await docker("image", "inspect", "--format={{.Id}}", tag)
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", digest) or (expected and expected != digest):
        raise ValueError("Image changed between rollout and grading")
    return digest


async def execute(name, request, reader):
    user = request["user"]
    if user not in {"root", "swe-agent"} or request["cwd"] != "/testbed":
        raise ValueError("Invalid execution context")
    home = "/root" if user == "root" else "/home/swe-agent"
    proc = await asyncio.create_subprocess_exec(
        "docker", "exec", "-i", "-u", user, "-w", "/testbed", "-e", "HOME=" + home,
        name, "/usr/bin/python3", "-I", "-c", RUNNER,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    proc.stdin.write(json.dumps(request["command"]).encode() + b"\n")
    cancel = asyncio.create_task(reader.readline())
    result = asyncio.gather(proc.stdout.read(), proc.stderr.read(), proc.wait())
    try:
        done, _ = await asyncio.wait((result, cancel), return_when=asyncio.FIRST_COMPLETED)
        if cancel in done:
            line = cancel.result()
            if line and json.loads(line) != {"op": "cancel"}:
                raise ValueError("Concurrent command on one sandbox")
            proc.stdin.close()
        stdout, stderr, _ = await asyncio.wait_for(result, 6)
        if proc.returncode:
            raise RuntimeError(stderr[-2000:].decode(errors="replace"))
        return json.loads(stdout)
    finally:
        cancel.cancel()
        await asyncio.gather(cancel, return_exceptions=True)
        proc.stdin.close()
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


async def serve(reader):
    request = json.loads(await reader.readline())
    if (request["op"] != "start" or type(request["timeout"]) is not int
            or not 0 < request["timeout"] <= 5400):
        raise ValueError("Expected start with a bounded lifetime")
    runtime = request["runtime"]
    if runtime not in {"runsc", "runc"}:
        raise ValueError("Unsupported Docker runtime")
    digest = await resolve(request["image"], request["image_id"])
    name = "swe-smith-" + uuid.uuid4().hex
    try:
        await docker(
            "run", "--detach", "--rm", "--name", name, f"--runtime={runtime}", "--network=none",
            "--security-opt=no-new-privileges", "--cpus=1", "--memory=2g", "--memory-swap=2g",
            "--pids-limit=512", "--user=0", "--workdir=/testbed", "--entrypoint=/bin/sleep",
            digest, str(request["timeout"]),
        )
        print(json.dumps(dict(sandbox_id=name, image_id=digest, runtime=runtime)), flush=True)
        while line := await reader.readline():
            request = json.loads(line)
            if request["op"] == "cancel":
                continue  # Command finished just as the deadline elapsed.
            if request["op"] == "write" and request["path"] in UPLOADS:
                await docker("exec", "-i", "-u", "root", name, "/bin/bash", "-c",
                             'cat > "$1"', "upload", request["path"],
                             data=base64.b64decode(request["data"], validate=True))
                response = {}
            elif request["op"] == "run":
                response = await execute(name, request, reader)
            else:
                raise ValueError("Unknown operation")
            print(json.dumps(response, ensure_ascii=False), flush=True)
    finally:
        try:
            await docker("rm", "-f", name, timeout=7)
        except RuntimeError as error:
            if "No such container" not in str(error):
                raise


async def main():
    reader = asyncio.StreamReader(limit=16 << 20)
    await asyncio.get_running_loop().connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
    try:
        await serve(reader)
    except Exception as error:
        print(json.dumps({"error": str(error)}), flush=True)
        raise


if __name__ == "__main__":
    if os.environ.get("SSH_ORIGINAL_COMMAND") != "swe-smith-v1":
        sys.exit("Expected swe-smith-v1")
    asyncio.run(main())
