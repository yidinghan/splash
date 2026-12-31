import io
import os
import signal
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from dev.tools import deploy_splash_release as deploy


class ReleaseSwitchTest(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.old = self.home / "previous"
        self.new = self.home / "candidate"
        self.staged = self.home / ".staging"
        self.staged.mkdir()
        self.launcher = self.home / "serve.sh"
        self.original = (
            "#!/bin/bash\n"
            'SPLASH_LIBEXEC_DIR="${SPLASH_LIBEXEC_DIR:-'
            + str(self.old)
            + '}"  # default\n'
            'ENGINE_BINARY="${ENGINE_BINARY:-' + str(self.old) + '/engine/splash}"\n'
            'CACHE_TTL_DAYS="${CACHE_TTL_DAYS:-7}"\n'
            'exec "$ENGINE_BINARY" "$@"\n'
        )
        self.launcher.write_text(self.original)
        self.launcher.chmod(0o750)
        self.updated = deploy.launcher_defaults(self.original, self.old, self.new)
        self.server = deploy.Server(self.launcher, 8888, "example")
        self.output = self.enterContext(redirect_stdout(io.StringIO()))

    def test_defaults_round_trip_without_touching_other_settings(self):
        self.assertEqual(
            self.updated, self.original.replace(str(self.old), str(self.new))
        )
        self.assertEqual(
            deploy.launcher_defaults(self.updated, self.new, self.old), self.original
        )
        for content in (
            self.updated,
            self.original * 2,
            self.original.replace("ENGINE_BINARY", "OTHER"),
        ):
            with self.assertRaises(RuntimeError):
                deploy.launcher_defaults(content, self.old, self.new)

    def test_listener_and_queue_checks(self):
        status = {
            "instance": {"pid": 987, "port": 8888, "host": deploy.LOOPBACK},
            "identity": {"cache": {"build_id": "source"}},
            "ready": True,
            "metal": {"healthy": True},
            "transport": {"status_stale": False},
            "active_requests": [],
            "scheduler": {"queued": 0},
            "admission": {"waiting": 0},
            "frontend": {"active": 0, "waiting": 0},
            "http": {"requests": {"active": 0}},
        }
        command = f"{os.getuid()} python -m server.server model --binary {self.old}/engine/splash --port 8888"
        with (
            mock.patch.object(subprocess, "check_output") as output,
            mock.patch.object(self.server, "request") as request,
        ):
            output.side_effect = ["987\n", command]
            with self.assertRaises(RuntimeError):
                self.server.inspect(self.new, "source")
            request.assert_not_called()
            for section, field in (
                (None, None),
                ("scheduler", "queued"),
                ("admission", "waiting"),
                ("frontend", "active"),
                ("frontend", "waiting"),
                ("http", "active"),
                ("transport", "status_stale"),
            ):
                output.side_effect = ["987\n987\n", command]
                request.side_effect = [None, status, {"status": "ready"}]
                if section is None:
                    self.assertEqual(
                        self.server.inspect(self.old, "source", idle=True), 987
                    )
                    continue
                subject = (
                    status["http"]["requests"] if section == "http" else status[section]
                )
                with (
                    mock.patch.dict(subject, {field: 1}),
                    self.assertRaises(RuntimeError),
                ):
                    self.server.inspect(self.old, "source", idle=True)

    def test_no_credentials_in_errors_or_child_arguments(self):
        with mock.patch.object(deploy.http.client, "HTTPConnection") as connection:
            connection.return_value.getresponse.return_value.status = 302
            with self.assertRaisesRegex(RuntimeError, "302") as raised:
                self.server.request("/status")
            self.assertNotIn(self.server.key, str(raised.exception))
            connection.return_value.request.assert_called_once()
        with (
            mock.patch.dict(
                os.environ, {"SPLASH_API_KEY": "ignored", "CLEAR_CACHE": "1"}
            ),
            mock.patch.object(subprocess, "Popen") as popen,
        ):
            self.server.start(self.new, None)
            self.assertEqual(popen.call_args.args[0], [self.launcher])
            env = popen.call_args.kwargs["env"]
            self.assertNotIn("SPLASH_API_KEY", env)
            self.assertEqual(env["CLEAR_CACHE"], "0")
            self.assertEqual(env["CACHE_TTL_DAYS"], "0")
            self.assertEqual(env["ENGINE_BINARY"], str(self.new / "engine/splash"))

    def exercise(self, *, failure=None, rollback=False):
        server = mock.Mock(launcher=self.launcher)
        self.called = server
        server.inspect.return_value = 987
        server.start.side_effect = [mock.Mock(pid=988), mock.Mock(pid=989)]
        current, target = self.old, self.new
        original, updated = self.original, self.updated
        if rollback:
            current, target = target, current
            original, updated = updated, original
            self.launcher.write_text(original)
        if failure == "busy":
            server.inspect.side_effect = RuntimeError("busy")
        if failure == "startup":
            server.wait_ready.side_effect = [RuntimeError("startup"), None]
        if failure == "generation":
            server.smoke.side_effect = RuntimeError("generation")
        if failure == "launcher":
            self.launcher.write_text("# changed externally\n")
        with (
            mock.patch.object(os, "kill") as kill,
            mock.patch.object(deploy, "wait_stopped"),
            mock.patch.object(deploy, "gpu_tests") as gpu,
        ):
            self.kill = kill
            self.gpu = gpu
            if failure == "gpu":
                gpu.side_effect = RuntimeError("gpu")
            if failure == "interrupt":
                gpu.side_effect = lambda: signal.raise_signal(signal.SIGTERM)
            deploy.switch(
                server,
                current,
                target,
                "current",
                "target",
                original.encode(),
                updated.encode(),
                candidate=None if rollback else self.staged,
            )

    def test_success_and_manual_rollback(self):
        self.exercise()
        self.kill.assert_called_once_with(987, signal.SIGTERM)
        self.gpu.assert_called_once()
        self.called.smoke.assert_called_once()
        self.assertEqual(self.launcher.read_text(), self.updated)
        self.assertEqual(self.launcher.stat().st_mode & 0o777, 0o750)
        self.assertEqual(
            next((self.home / "logs").glob("*.bak")).read_text(), self.original
        )
        self.assertTrue(self.new.is_dir())
        self.exercise(rollback=True)
        self.gpu.assert_not_called()
        self.assertEqual(self.launcher.read_text(), self.original)
        self.assertTrue(self.new.is_dir())

    def test_busy_or_edited_launcher_never_stops_the_server(self):
        for reason in ("busy", "launcher"):
            with self.assertRaises(RuntimeError):
                self.exercise(failure=reason)
            self.kill.assert_not_called()
            self.called.start.assert_not_called()
            self.assertFalse(self.new.exists())

    def test_failures_and_termination_restore_previous_server(self):
        for reason in ("gpu", "startup", "generation", "interrupt"):
            with (
                self.subTest(reason=reason),
                self.assertRaises((RuntimeError, InterruptedError)),
            ):
                self.exercise(failure=reason)
            self.assertEqual(self.called.start.call_args.args[0], self.old)
            self.assertEqual(self.called.wait_ready.call_args.args[1], self.old)
            self.assertEqual(self.launcher.read_text(), self.original)
            self.assertFalse(self.new.exists())
            self.assertTrue(self.staged.is_dir())

    def test_failed_build_or_existing_destination_never_enters_cutover(self):
        key = self.home / "auth"
        key.write_text("example")
        args = [
            "deploy",
            "--launcher",
            str(self.launcher),
            "--key-file",
            str(key),
            "--previous",
            self.old.name,
            "--release",
            self.new.name,
            "--previous-commit",
            "1" * 40,
        ]
        with (
            mock.patch.object(deploy, "clean_commit", return_value="2" * 40),
            mock.patch.object(deploy, "release_identity", return_value="current"),
            mock.patch.object(deploy.Server, "inspect"),
            mock.patch.object(
                deploy, "stage", side_effect=RuntimeError("build")
            ) as stage,
            mock.patch.object(deploy, "switch") as switch,
        ):
            with self.assertRaisesRegex(RuntimeError, "build"):
                deploy.main(args)
            self.new.symlink_to(self.old)
            with self.assertRaisesRegex(RuntimeError, "overwrite"):
                deploy.main(args)
            stage.assert_called_once()
            switch.assert_not_called()
            self.assertEqual(self.launcher.read_text(), self.original)
