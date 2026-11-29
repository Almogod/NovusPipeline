"""
End to end: a real MCP client drives a separate server process through a whole workflow,
over stdio (how MCP clients launch it) and over authenticated HTTP. The repository and the
audit log are checked directly afterwards, not through the server.
"""
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time

from novuspipeline import auth
from test_enterprise import _free_port
from test_server import LEGACY_MODULE, WorkspaceTestCase  # also applies the test environment settings

TEST_MODULE = ("import unittest\nimport calc\n\n\nclass T(unittest.TestCase):\n"
               "    def test_api(self):\n        self.assertTrue(hasattr(calc, 'fetch'))\n")
EXPECTED_TOOLS = 27


async def workflow(client) -> dict:
    tools = {t.name for t in await client.list_tools()}
    audit = await client.call_tool("analyze_legacy_codebase", {"file_path": "calc.py"})
    run = await client.call_tool("run_autonomous_modernization_pipeline",
                                 {"file_path": "calc.py", "test_command": "python -m unittest test_calc",
                                  "branch_name": "novus/e2e"})
    return {"tools": tools, "audit": audit.content[0].text, "run": run.content[0].text}


class EndToEndTestCase(WorkspaceTestCase):

    def setUp(self) -> None:
        super().setUp()
        self.write("calc.py", LEGACY_MODULE)
        self.write("test_calc.py", TEST_MODULE)
        self.commit_all("legacy module and its test")
        self.head = self.repo.head.commit.hexsha
        data = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(data.cleanup)
        self.audit_log = os.path.join(data.name, "audit.jsonl")
        self.env = dict(os.environ, NOVUS_DATA_DIR=data.name, NOVUS_AUDIT_LOG=self.audit_log, NOVUS_POLICY_FILE="",
                        NOVUS_AUTH_TOKENS_FILE="", NOVUS_AUTH_TOKEN="", NOVUS_LEARN_FROM_HISTORY="0")

    def check_outcome(self, result: dict, transport: str, principal: str) -> None:
        self.assertEqual(len(result["tools"]), EXPECTED_TOOLS, sorted(result["tools"]))
        self.assertIn("run_autonomous_modernization_pipeline", result["tools"])
        self.assertIn("urllib2", result["audit"])
        self.assertIn("Completed Successfully", result["run"], result["run"])
        # The repository itself: one new branch with only the modernized file; nothing else moved.
        self.assertEqual(set(self.repo.git.show("--name-only", "--format=", "novus/e2e").split()), {"calc.py"})
        self.assertIn("urllib.request", self.repo.git.show("novus/e2e:calc.py"))
        self.assertEqual(self.repo.active_branch.name, "main")
        self.assertEqual(self.repo.head.commit.hexsha, self.head)
        self.assertEqual(self.read("calc.py"), LEGACY_MODULE)
        self.assertFalse(self.repo.is_dirty(untracked_files=False))
        # The audit log: every call, attributed to the caller and the transport.
        with open(self.audit_log, encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        calls = {r["tool"]: r for r in records}
        self.assertEqual(calls["run_autonomous_modernization_pipeline"]["outcome"], "ok")
        self.assertEqual(calls["analyze_legacy_codebase"]["transport"], transport)
        self.assertEqual(calls["run_autonomous_modernization_pipeline"]["principal"], principal)


class TestStdio(EndToEndTestCase):

    def test_workflow_over_stdio(self):
        from fastmcp import Client
        from fastmcp.client.transports import StdioTransport

        transport = StdioTransport(sys.executable, ["-m", "novuspipeline", "serve", "--workspace", self.root],
                                   env=self.env, cwd=self.root)

        async def run():
            async with Client(transport) as client:
                return await workflow(client)
        # A stray print to stdout would corrupt the JSON-RPC stream and fail here.
        result = asyncio.run(asyncio.wait_for(run(), timeout=600))
        import getpass
        self.check_outcome(result, "mcp-stdio", getpass.getuser())


class TestHttp(EndToEndTestCase):

    def test_workflow_over_authenticated_http(self):
        import httpx2 as httpx
        from fastmcp import Client
        from fastmcp.client.auth import BearerAuth

        token = auth.new_token()
        tokens = os.path.join(os.path.dirname(self.audit_log), "tokens.toml")
        with open(tokens, "w", encoding="utf-8") as f:
            f.write(auth.token_entry_toml("e2e-developer", token, "developer") + "\n")
        port = _free_port()
        proc = subprocess.Popen([sys.executable, "-m", "novuspipeline", "serve", "--workspace", self.root,
                                 "--transport", "http", "--host", "127.0.0.1", "--port", str(port)],
                                env=dict(self.env, NOVUS_AUTH_TOKENS_FILE=tokens),
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.addCleanup(proc.wait, 10)
        self.addCleanup(proc.kill)
        base = f"http://127.0.0.1:{port}"
        deadline = time.time() + 90
        while True:
            try:
                if httpx.get(f"{base}/livez", timeout=2).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            if proc.poll() is not None or time.time() > deadline:
                self.fail(f"server did not start: {proc.stderr.read().decode(errors='replace')}")
            time.sleep(0.5)

        async def run():
            async with Client(f"{base}/mcp", auth=BearerAuth(token), timeout=600) as client:
                return await workflow(client)
        result = asyncio.run(run())
        # A developer sees the write tools but not the destructive ones (admin only).
        self.assertNotIn("apply_code_modernization", result["tools"])
        result["tools"] |= {"apply_code_modernization", "create_git_migration_pr", "finalize_git_migration_pr",
                            "remove_rag_document", "reset_rag_database", "remove_modernization_rule"}
        self.check_outcome(result, "mcp-http", "e2e-developer")
