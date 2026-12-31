"""Build and switch a local, authenticated Splash launcher between sibling releases.

Run with python -m dev.tools.deploy_splash_release from a clean checkout.
The launcher must read SPLASH_LIBEXEC_DIR and ENGINE_BINARY from the environment
with absolute defaults and exec the server. Only those two defaults change.
"""

import argparse
import fcntl
import http.client
import json
import os
import re
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from dev.tools import build_identity, package

BUILD = package.ROOT / "build"
TESTS = BUILD / "engine-tests"
CPU = {
    "kernel-selection": ["dev/tests/engine/kernel_selection_golden.txt"],
    "operator-workspace": [],
    "model-execution-plans": [],
    "moe-formats": [],
    "engine": [],
    "native-arguments": [
        "dev/tests/engine/native_command_golden.txt",
        "dev/tests/fixtures/model-configs",
    ],
    "slot-recycler": [],
    "verify-budget": [],
}
GPU = ("target-sampling", "target-sampling-16", "gguf-moe", "gguf-moe-e512")
LOOPBACK = "127.0.0.1"


def clean_commit():
    if package.git("status", "--porcelain"):
        raise RuntimeError("Deploy from a clean checkout.")
    return package.git("rev-parse", "HEAD").strip()


def release_identity(directory, commit):
    if directory.is_symlink() or not directory.is_dir():
        raise RuntimeError(f"Expected a release directory at {directory}")
    metadata = json.loads((directory / "release.json").read_bytes())
    if metadata["commit"] != commit or metadata["version"] != "1.9.3":
        raise RuntimeError(f"Unexpected release at {directory}")
    engine = directory / "engine"
    binary = engine / "splash"
    if (
        not os.access(binary, os.X_OK)
        or not (engine / "splash.metallib").stat().st_size
    ):
        raise RuntimeError(f"Incomplete release at {directory}")
    (identity,) = set(build_identity.BUILD_ID_PATTERN.findall(binary.read_bytes()))
    python = directory / "python/bin/python3"
    subprocess.run(
        [python, "-I", "-B", "-c", package.SMOKE_IMPORTS], cwd=directory, check=True
    )
    return identity.decode()


def stage(previous, destination, commit):
    print(
        "Building and checking the release with the current server online.", flush=True
    )
    subprocess.run(["make", "platform-check"], cwd=package.ROOT, check=True)
    subprocess.run(
        [sys.executable, "dev/tools/check_architecture.py"],
        cwd=package.ROOT,
        check=True,
    )
    targets = [
        "build/splash",
        "build/engine-tests/production-and-test.metallib",
        "build/engine-tests/host-step.metallib",
        *(f"build/engine-tests/{name}" for name in (*CPU, *GPU)),
    ]
    subprocess.run(["make", "-j4", *targets], cwd=package.ROOT, check=True)
    kernels = sorted((BUILD / "metal").glob("*/*.air"))
    if not kernels:
        raise RuntimeError("No production kernels to check.")
    subprocess.run(
        [sys.executable, "dev/tools/check_kernel_memory.py", *kernels],
        cwd=package.ROOT,
        check=True,
    )
    for name, args in CPU.items():
        subprocess.run([TESTS / name, *args], cwd=package.ROOT, check=True)
    package.stage_runtime(destination, "1.9.3", {"commit": commit, "clean": True})
    python = previous / "python"
    target = python.readlink() if python.is_symlink() else python
    (destination / "python").symlink_to(
        python.parent / target, target_is_directory=True
    )
    identity = release_identity(destination, commit)
    if (
        identity
        != json.loads((BUILD / "engine/build-identity.json").read_bytes())["build_id"]
    ):
        raise RuntimeError("The staged engine differs from the build stamp.")
    if clean_commit() != commit:
        raise RuntimeError("Checkout changed during the build.")
    return identity


def gpu_tests():
    # Chained stress alone skips the streamed resident/loaded comparison.
    env = os.environ.copy()
    env.pop("MTL_SHADER_VALIDATION", None)
    for test in GPU:
        if test.startswith("target-sampling"):
            runs = [(BUILD / "splash.metallib", "gather")]
        else:
            library = TESTS / "production-and-test.metallib"
            runs = [(library, "streamed"), (library, "chained-stress", "1")]
        for args in runs:
            print("Checking", test, *args[1:], flush=True)
            subprocess.run(
                [TESTS / test, *args],
                cwd=package.ROOT,
                env=env,
                timeout=600,
                check=True,
            )


def launcher_defaults(content, current, target):
    for name, suffix in (
        ("SPLASH_LIBEXEC_DIR", ""),
        ("ENGINE_BINARY", "/engine/splash"),
    ):
        prefix = name + '="${' + name + ":-"
        before = prefix + str(current) + suffix + '}"'
        after = prefix + str(target) + suffix + '}"'
        pattern = rf"^{re.escape(before)}(?=[ \t]*(?:#|$))"
        content, count = re.subn(pattern, lambda _: after, content, flags=re.MULTILINE)
        if count != 1:
            raise RuntimeError(
                f"Expected exactly one {name} default for {current.name}"
            )
    subprocess.run(
        ["/bin/bash", "-n"],
        text=True,
        input=content,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return content


class Server:
    def __init__(self, launcher, port, key):
        self.launcher = launcher
        self.port = port
        self.key = key

    def request(self, route, *, auth=True, data=None, expected=200):
        # Keep the credential out of argv, proxy settings, redirects and error output.
        connection = http.client.HTTPConnection(
            LOOPBACK, self.port, timeout=120 if data else 10
        )
        headers = {"Authorization": "Bearer " + self.key} if auth else {}
        try:
            if data:
                headers["Content-Type"] = "application/json"
                connection.request("POST", route, json.dumps(data), headers)
            else:
                connection.request("GET", route, headers=headers)
            response = connection.getresponse()
            if response.status != expected:
                raise RuntimeError(
                    f"{route} returned HTTP {response.status}, expected {expected}"
                )
            if expected == 200:
                return json.loads(response.read())
        finally:
            connection.close()

    def inspect(self, release, identity, *, idle=False, child=None):
        # Check the OS listener and command before authenticating or signalling.
        owners = set(
            subprocess.check_output(
                ["/usr/sbin/lsof", "-nP", "-t", f"-iTCP:{self.port}", "-sTCP:LISTEN"],
                text=True,
            ).split()
        )
        if len(owners) != 1 or not next(iter(owners)).isdigit():
            raise RuntimeError("Expected a single listener.")
        pid = int(owners.pop())
        if pid <= 1 or (child is not None and child.pid != pid):
            raise RuntimeError("Unexpected listener PID.")
        command = subprocess.check_output(
            ["ps", "-ww", "-p", str(pid), "-o", "uid=", "-o", "command="], text=True
        )
        uid, argv = command.strip().split(maxsplit=1)
        binary = release / "engine/splash"
        if (
            int(uid) != os.getuid()
            or " -m server.server " not in argv
            or f" --binary {binary} " not in argv + " "
        ):
            raise RuntimeError("Listener is not the expected Splash release.")
        self.request("/status", auth=False, expected=401)
        status = self.request("/status")
        instance = status["instance"]
        if (
            instance["pid"] != pid
            or instance["port"] != self.port
            or instance["host"] != LOOPBACK
            or status["identity"]["cache"]["build_id"] != identity
            or status["ready"] is not True
            or status["metal"]["healthy"] is not True
            or status["transport"]["status_stale"] is not False
            or self.request("/ready", auth=False)["status"] != "ready"
        ):
            raise RuntimeError("Unexpected server identity or unhealthy engine.")
        if idle and any(
            (
                status["active_requests"],
                status["scheduler"]["queued"],
                status["admission"]["waiting"],
                status["frontend"]["active"],
                status["frontend"]["waiting"],
                status["http"]["requests"]["active"],
            )
        ):
            raise RuntimeError("Server is busy. Retry when idle.")
        return pid

    def start(self, release, log):
        env = {
            k: os.environ[k]
            for k in ("HOME", "USER", "PATH", "TMPDIR", "LANG")
            if k in os.environ
        }
        env.update(
            SPLASH_LIBEXEC_DIR=str(release),
            ENGINE_BINARY=str(release / "engine/splash"),
            HOST=LOOPBACK,
            PORT=str(self.port),
            CLEAR_CACHE="0",
            CACHE_TTL_DAYS="0",
        )
        return subprocess.Popen(
            [self.launcher],
            cwd=self.launcher.parent,
            env=env,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )

    def wait_ready(self, child, release, identity):
        deadline = time.monotonic() + 480
        while time.monotonic() < deadline:
            if child.poll() is not None:
                raise RuntimeError(
                    f"{release.name} exited with status {child.returncode}."
                )
            try:
                if self.request("/ready", auth=False)["status"] == "ready":
                    break
            except (OSError, http.client.HTTPException, RuntimeError):
                pass
            time.sleep(2)
        else:
            raise RuntimeError(f"{release.name} did not become ready.")
        self.inspect(release, identity, child=child)

    def smoke(self):
        model = self.request("/v1/models")["data"][0]["id"]
        result = self.request(
            "/v1/chat/completions",
            data={
                "model": model,
                "messages": [{"role": "user", "content": "Say OK."}],
                "temperature": 0.6,
                "max_tokens": 16,
                "stream": False,
            },
        )
        if not result["choices"] or result["usage"]["completion_tokens"] < 1:
            raise RuntimeError("The generation probe produced no tokens.")


def wait_stopped(pid):
    for _ in range(180):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.5)
    raise RuntimeError("Timed out waiting for the original process. No forced stop.")


def switch(
    server, current, target, current_id, target_id, original, updated, *, candidate=None
):
    launcher = server.launcher
    logs = launcher.parent / "logs"
    logs.mkdir(exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=launcher.parent, prefix=".switch-") as work,
        tempfile.NamedTemporaryFile(
            dir=logs, prefix=f"{target.name}-", suffix=".log", delete=False
        ) as log,
    ):
        replacement = Path(work) / launcher.name
        replacement.write_bytes(updated)
        replacement.chmod(stat.S_IMODE(launcher.stat().st_mode))
        with tempfile.NamedTemporaryFile(
            dir=logs, prefix=launcher.name + ".", suffix=".bak", delete=False
        ) as backup:
            backup.write(original)
        print(f"Server log {log.name}\nLauncher backup {backup.name}", flush=True)
        pid = server.inspect(current, current_id, idle=True)
        if launcher.read_bytes() != original:
            raise RuntimeError("Launcher changed during preparation.")
        # Defer cancellation across stop/spawn. A signal must never leave a new
        # listener running without a handle, or interrupt recovery of the old one.
        cancelled = []
        signals = (signal.SIGHUP, signal.SIGINT, signal.SIGTERM)
        handlers = {
            s: signal.signal(s, lambda number, _: cancelled.append(number))
            for s in signals
        }
        child = None
        installed = None
        stopped = False
        try:
            print(f"Stopping idle server {pid}.", flush=True)
            os.kill(pid, signal.SIGTERM)
            wait_stopped(pid)
            stopped = True
            if candidate is not None and not cancelled:
                gpu_tests()
            if cancelled:
                raise InterruptedError("Switch cancelled.")
            if candidate is not None:
                if os.path.lexists(target):
                    raise RuntimeError(f"Refusing to overwrite {target}.")
                installed = candidate.stat()
                candidate.rename(target)
            child = server.start(target, log)
            server.wait_ready(child, target, target_id)
            server.smoke()
            server.inspect(target, target_id, child=child)
            if cancelled or launcher.read_bytes() != original:
                raise InterruptedError("Switch interrupted or launcher changed.")
            # Until the candidate serves a request, the on-disk defaults still
            # select the original server, including after an abrupt shutdown.
            os.replace(replacement, launcher)
        except BaseException:
            if stopped:
                if child is not None and child.poll() is None:
                    child.terminate()
                    child.wait(timeout=90)
                restored = server.start(current, log)
                server.wait_ready(restored, current, current_id)
                if (
                    installed is not None
                    and not candidate.exists()
                    and os.path.samestat(installed, target.lstat())
                ):
                    target.rename(candidate)
                print(
                    f"Restored {current.name}, PID {restored.pid}, ready.", flush=True
                )
            raise
        finally:
            for number, handler in handlers.items():
                signal.signal(number, handler)
        print(
            f"{target.name} ready, PID {child.pid}. Authentication and generation passed."
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "deploy", "rollback"))
    parser.add_argument("--launcher", required=True, type=Path)
    parser.add_argument("--key-file", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--previous", required=True, help="Current release name beside the launcher"
    )
    parser.add_argument("--previous-commit", required=True)
    parser.add_argument(
        "--release", required=True, help="New release name beside the launcher"
    )
    args = parser.parse_args(argv)
    if not all(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name)
        for name in (args.previous, args.release)
    ):
        parser.error("Releases must be directory names.")
    if args.previous == args.release or not re.fullmatch(
        "[0-9a-f]{40}", args.previous_commit
    ):
        parser.error("Use distinct releases and a full previous commit.")
    if not 0 < args.port < 65536:
        parser.error("Invalid port.")
    if args.launcher.is_symlink() or not os.access(args.launcher, os.X_OK):
        parser.error("Expected an executable, non-symlink launcher.")
    launcher = args.launcher.resolve(strict=True)
    home = launcher.parent
    previous, release = home / args.previous, home / args.release
    key = args.key_file.read_text().strip()
    if not key or not key.isascii() or not key.isprintable():
        parser.error("Invalid key file.")
    server = Server(launcher, args.port, key)
    rolling_back = args.action == "rollback"
    current, target = (release, previous) if rolling_back else (previous, release)
    with (
        (home / f".release-{args.port}.lock").open("a") as lock,
        tempfile.TemporaryDirectory(dir=home, prefix=".stage-") as stage_dir,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original = launcher.read_bytes()
        updated = launcher_defaults(original.decode(), current, target).encode()
        commit = clean_commit()
        old_id = release_identity(previous, args.previous_commit)
        candidate = None
        if rolling_back:
            current_id, target_id = release_identity(release, commit), old_id
        else:
            if os.path.lexists(release):
                raise RuntimeError(f"Refusing to overwrite {release}.")
            server.inspect(previous, old_id)
            candidate = Path(stage_dir) / "runtime"
            current_id, target_id = old_id, stage(previous, candidate, commit)
            if args.action == "check":
                print("Build, CPU checks and staging passed. Server unchanged.")
                return
        switch(
            server,
            current,
            target,
            current_id,
            target_id,
            original,
            updated,
            candidate=candidate,
        )


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        subprocess.SubprocessError,
        http.client.HTTPException,
    ) as error:
        sys.exit(f"Release switch failed: {error}")
