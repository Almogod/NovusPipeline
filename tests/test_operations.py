"""Running as a shared service: metrics, readiness and liveness, and API tokens reloaded without a restart."""
import asyncio
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from novuspipeline import app, audit, auth, metrics
from test_enterprise import PolicyTestCase, _free_port
from test_server import WorkspaceTestCase, server  # also applies the test environment settings

METRICS_TOKEN = "m" * 32


class FakeRequest:
    def __init__(self, authorization: str | None = None) -> None:
        self.headers = {"authorization": authorization} if authorization is not None else {}


def call(handler, request=None):
    return asyncio.run(handler(request))


class TestMetricsFormat(unittest.TestCase):

    def setUp(self) -> None:
        metrics.reset()
        self.addCleanup(metrics.reset)

    def test_counters_histograms_and_label_escaping(self):
        metrics.tool_call('we"ird\\name', "read", "ok", 0.2)
        metrics.tool_call('we"ird\\name', "read", "ok", 7.0)
        text = metrics.render({"novus_ready": ("help", 1.0)})
        self.assertIn('novus_tool_calls_total{tool="we\\"ird\\\\name",kind="read",outcome="ok"} 2', text)
        # buckets are cumulative; +Inf equals the count
        self.assertIn('novus_tool_duration_seconds_bucket{tool="we\\"ird\\\\name",kind="read",le="0.25"} 1', text)
        self.assertIn('novus_tool_duration_seconds_bucket{tool="we\\"ird\\\\name",kind="read",le="10"} 2', text)
        self.assertIn('novus_tool_duration_seconds_bucket{tool="we\\"ird\\\\name",kind="read",le="+Inf"} 2', text)
        self.assertIn('novus_tool_duration_seconds_count{tool="we\\"ird\\\\name",kind="read"} 2', text)
        self.assertIn("# TYPE novus_tool_calls_total counter", text)
        self.assertIn("novus_ready 1", text)
        self.assertRegex(text, r'novus_build_info\{version="[^"]+"\} 1')
        self.assertTrue(text.endswith("\n"))

    def test_metrics_token_is_checked_in_constant_time_and_never_empty(self):
        with mock.patch.dict(os.environ, {metrics.ENV_METRICS_TOKEN: METRICS_TOKEN}):
            self.assertTrue(metrics.authorized(f"Bearer {METRICS_TOKEN}"))
            self.assertFalse(metrics.authorized("Bearer wrong"))
            self.assertFalse(metrics.authorized(METRICS_TOKEN))  # no scheme
        with mock.patch.dict(os.environ, {metrics.ENV_METRICS_TOKEN: ""}):
            self.assertFalse(metrics.authorized("Bearer "))
        with mock.patch.dict(os.environ, {metrics.ENV_METRICS_TOKEN: "short"}):
            self.assertIn("at least 24", metrics.check_token_config())


class TestInstrumentation(PolicyTestCase):

    def setUp(self) -> None:
        super().setUp()
        metrics.reset()
        self.addCleanup(metrics.reset)

    def test_tool_calls_are_counted_and_timed(self):
        server.get_rag_stats()
        self.assertEqual(metrics.TOOL_CALLS.values[("get_rag_stats", "read", "ok")], 1)
        self.assertEqual(metrics.TOOL_SECONDS.series[("get_rag_stats", "read")][-1], 1)
        server.read_legacy_file("does-not-exist.py")
        self.assertEqual(metrics.TOOL_CALLS.values[("read_legacy_file", "read", "error")], 1)

    def test_calls_the_policy_refuses_are_counted_as_denied(self):
        self.set_policy('disabled_tools = ["get_rag_stats"]\n')
        self.assertIn("Error", server.get_rag_stats())
        self.assertEqual(metrics.TOOL_CALLS.values[("get_rag_stats", "read", "denied")], 1)
        self.assertNotIn(("get_rag_stats", "read"), metrics.TOOL_SECONDS.series)

    def test_sandbox_runs_are_counted_by_outcome(self):
        server.run_local_tests("python --version")
        self.assertEqual(metrics.SANDBOX_RUNS.values[("passed",)], 1)
        self.assertEqual(metrics.SANDBOX_SECONDS.series[()][-1], 1)


class TestProbes(PolicyTestCase):

    def test_livez_is_always_ok(self):
        self.assertEqual(call(app._livez).status_code, 200)

    def test_ready_in_a_git_workspace(self):
        ready, checks = app.readiness()
        self.assertTrue(ready, checks)
        self.assertEqual(checks["workspace_git"], "ok")
        self.assertEqual(call(app._readyz).status_code, 200)

    def test_not_ready_without_the_workspace_and_no_paths_are_revealed(self):
        missing = os.path.join(self.root, "gone")
        with mock.patch.object(app, "WORKSPACE_ROOT", missing):
            response = call(app._readyz)
        self.assertEqual(response.status_code, 503)
        self.assertNotIn(missing.encode(), response.body)
        self.assertIn(b'"workspace":"failed"', response.body)

    def test_not_ready_with_an_invalid_policy(self):
        self.set_policy("no_such_setting = true\n")
        ready, checks = app.readiness()
        self.assertFalse(ready)
        self.assertEqual(checks["policy"], "failed")

    def test_not_ready_when_the_audit_log_is_not_writable(self):
        blocker = os.path.join(self.admin.name, "a-file")
        open(blocker, "w").close()
        with mock.patch.dict(os.environ, {audit.ENV_AUDIT_LOG: os.path.join(blocker, "audit.jsonl")}):
            ready, checks = app.readiness()
        self.assertFalse(ready)
        self.assertEqual(checks["audit_log"], "failed")

    def test_a_workspace_without_git_is_only_a_warning(self):
        plain = tempfile.mkdtemp()
        with mock.patch.object(app, "WORKSPACE_ROOT", plain):
            ready, checks = app.readiness()
        self.assertTrue(ready, checks)
        self.assertEqual(checks["workspace_git"], "warning")


class TestMetricsEndpoint(PolicyTestCase):

    def test_off_unless_a_metrics_token_is_configured(self):
        with mock.patch.dict(os.environ, {metrics.ENV_METRICS_TOKEN: ""}):
            self.assertEqual(call(app._metrics, FakeRequest(f"Bearer {METRICS_TOKEN}")).status_code, 404)

    def test_requires_the_metrics_token(self):
        with mock.patch.dict(os.environ, {metrics.ENV_METRICS_TOKEN: METRICS_TOKEN}):
            self.assertEqual(call(app._metrics, FakeRequest()).status_code, 401)
            self.assertEqual(call(app._metrics, FakeRequest("Bearer " + "x" * 32)).status_code, 401)
            response = call(app._metrics, FakeRequest(f"Bearer {METRICS_TOKEN}"))
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/plain; version=0.0.4"))
        self.assertIn(b"novus_ready 1", response.body)

    def test_a_short_metrics_token_stops_startup(self):
        with mock.patch.dict(os.environ, {metrics.ENV_METRICS_TOKEN: "short", auth.ENV_TOKENS_FILE: "",
                                          auth.ENV_SHARED_TOKEN: ""}), \
                self.assertRaises(server.StartupError):
            server.prepare_server("http", "127.0.0.1")


class TestTokenReload(unittest.TestCase):

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "tokens.toml")
        patcher = mock.patch.object(auth.TokensFileVerifier, "RELOAD_INTERVAL", 0.0)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write(self, *entries: str) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("\n\n".join(entries) + "\n")

    def verify(self, verifier, token):
        return asyncio.run(verifier.verify_token(token))

    def test_added_revoked_and_invalid_files_take_effect_without_a_restart(self):
        alice, bob = auth.new_token(), auth.new_token()
        self.write(auth.token_entry_toml("alice", alice, "viewer"))
        verifier = auth.TokensFileVerifier(self.path)
        self.assertIsNotNone(self.verify(verifier, alice))
        self.assertIsNone(self.verify(verifier, bob))

        self.write(auth.token_entry_toml("bob", bob, "developer"))  # alice revoked, bob added
        self.assertIsNone(self.verify(verifier, alice))
        self.assertEqual(self.verify(verifier, bob).client_id, "bob")

        self.write("[[token]]\nname = 'broken'\n")  # invalid: fail closed
        self.assertIsNone(self.verify(verifier, bob))
        self.assertIn("sha256", verifier.problem)

        os.remove(self.path)  # missing: still closed
        self.assertIsNone(self.verify(verifier, bob))

        self.write(auth.token_entry_toml("bob", bob, "developer"))  # fixed
        self.assertIsNotNone(self.verify(verifier, bob))
        self.assertIsNone(verifier.problem)

    def test_an_invalid_file_still_stops_startup(self):
        self.write("[[token]]\nname = 'broken'\n")
        with self.assertRaises(auth.AuthConfigError):
            auth.TokensFileVerifier(self.path)

    def test_readiness_reports_a_broken_tokens_file(self):
        token = auth.new_token()
        self.write(auth.token_entry_toml("alice", token, "viewer"))
        with mock.patch.dict(os.environ, {auth.ENV_TOKENS_FILE: self.path, auth.ENV_SHARED_TOKEN: "",
                                          auth.ENV_OIDC_JWKS: "", auth.ENV_OIDC_ISSUER: "", auth.ENV_OIDC_AUDIENCE: ""}):
            auth.build_verifier()
        self.addCleanup(setattr, auth, "_TOKENS_FILE", None)
        self.assertEqual(auth.tokens_file_status(), (True, None))
        self.write("not = [valid")
        used, problem = auth.tokens_file_status()
        self.assertTrue(used)
        self.assertTrue(problem)


class TestSharedServiceEndToEnd(WorkspaceTestCase):
    """A real HTTP server: probes, the metrics endpoint, and revoking a token by editing the file."""

    def test_probes_metrics_and_live_token_revocation(self):
        import httpx2 as httpx
        from fastmcp import Client
        from fastmcp.client.auth import BearerAuth

        token = auth.new_token()
        tokens = os.path.join(self.root, "..", f"tokens-ops-{os.getpid()}.toml")
        with open(tokens, "w", encoding="utf-8") as f:
            f.write(auth.token_entry_toml("ops-bot", token, "viewer") + "\n")
        self.addCleanup(os.remove, tokens)
        port = _free_port()
        env = dict(os.environ, NOVUS_AUTH_TOKENS_FILE=tokens, NOVUS_METRICS_TOKEN=METRICS_TOKEN,
                   NOVUS_POLICY_FILE="", NOVUS_AUDIT_LOG="")
        proc = subprocess.Popen([sys.executable, "-m", "novuspipeline", "serve", "--workspace", self.root,
                                 "--transport", "http", "--host", "127.0.0.1", "--port", str(port)],
                                env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.addCleanup(proc.wait, 10)
        self.addCleanup(proc.kill)
        base = f"http://127.0.0.1:{port}"
        deadline = time.time() + 90
        while True:
            try:
                live = httpx.get(f"{base}/livez", timeout=2)
                break
            except httpx.TransportError:
                if proc.poll() is not None or time.time() > deadline:
                    self.fail(f"server did not start: {proc.stderr.read().decode(errors='replace')}")
                time.sleep(0.5)
        self.assertEqual(live.status_code, 200)
        ready = httpx.get(f"{base}/readyz", timeout=10)
        self.assertEqual(ready.status_code, 200, ready.text)
        self.assertEqual(ready.json()["checks"]["auth_tokens_file"], "ok")
        self.assertEqual(httpx.get(f"{base}/metrics", timeout=5).status_code, 401)
        # the metrics token is not an MCP token
        self.assertEqual(httpx.post(f"{base}/mcp", json={}, timeout=5,
                                    headers={"Authorization": f"Bearer {METRICS_TOKEN}"}).status_code, 401)

        async def stats(bearer):
            async with Client(f"{base}/mcp", auth=BearerAuth(bearer)) as client:
                return await client.call_tool("get_rag_stats", {})
        self.assertFalse(asyncio.run(stats(token)).is_error)

        scrape = httpx.get(f"{base}/metrics", timeout=10, headers={"Authorization": f"Bearer {METRICS_TOKEN}"})
        self.assertEqual(scrape.status_code, 200)
        self.assertIn('novus_tool_calls_total{tool="get_rag_stats",kind="read",outcome="ok"} 1', scrape.text)
        self.assertIn("novus_auth_enabled 1", scrape.text)

        with open(tokens, "w", encoding="utf-8") as f:  # revoke: an empty token list is invalid -> closed
            f.write("# all tokens revoked\n")
        deadline = time.time() + 15
        while True:
            try:
                asyncio.run(stats(token))
                accepted = True
            except Exception:
                accepted = False
            if not accepted:
                break
            if time.time() > deadline:
                self.fail("a revoked token was still accepted 15 s after the tokens file changed")
            time.sleep(0.5)
        ready = httpx.get(f"{base}/readyz", timeout=10)
        self.assertEqual(ready.status_code, 503)
        self.assertEqual(ready.json()["checks"]["auth_tokens_file"], "failed")
        scrape = httpx.get(f"{base}/metrics", timeout=10, headers={"Authorization": f"Bearer {METRICS_TOKEN}"})
        self.assertIn('novus_auth_token_file_reloads_total{result="error"} 1', scrape.text)
        self.assertIn("novus_ready 0", scrape.text)


if __name__ == "__main__":
    unittest.main()
