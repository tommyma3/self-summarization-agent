"""Executed inside the container, under the requested container uid."""
import asyncio
import json
import os
import signal
import sys


async def capture(stream):
    # Preserve enough head and tail for RECAP to apply its own character limit.
    limit = 2_100_000
    head = bytearray()
    tail = bytearray()
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            break
        take = min(limit - len(head), len(chunk))
        head.extend(chunk[:take])
        tail.extend(chunk[take:])
        if len(tail) > limit * 2:
            del tail[:-limit]
    return (head + tail[-limit:]).decode("utf-8", "replace")


async def main():
    command = json.loads(sys.stdin.buffer.readline())
    # RECAP uses exec setsid for shell actions. Avoid making that shell a
    # session leader first, which would cause setsid to fork and lose its PID.
    wrapped = command.startswith("export PATH=") and "; exec setsid /bin/bash -c " in command
    proc = await asyncio.create_subprocess_exec(
        "/bin/bash", "-c", command, start_new_session=not wrapped,
        stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    loop = asyncio.get_running_loop()

    def cancel():
        loop.remove_reader(0)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            if proc.returncode is None:
                proc.kill()

    # Closing the exec's stdin cancels the entire command group.
    loop.add_reader(0, cancel)
    try:
        code, stdout, stderr = await asyncio.gather(proc.wait(), capture(proc.stdout), capture(proc.stderr))
    finally:
        loop.remove_reader(0)
    print(json.dumps(dict(exit_code=code if code >= 0 else 128 - code, stdout=stdout, stderr=stderr),
                     ensure_ascii=False))


asyncio.run(main())
