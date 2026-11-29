"""
Guards the preconditions behind the dependency advisories ignored by the CI audit
(see SECURITY.md, "Dependency advisories").

chromadb CVE-2026-45829 / 45830 / 45831 / 45833 are only reachable through Chroma's
own HTTP server (FastAPI app, `chroma run`), its auth/RBAC providers, and embedding
functions rebuilt from request or persisted config with `trust_remote_code`.
NovusPipeline must keep using the embedded client with its own embedding function.
If one of these tests fails, the ignore list in .github/workflows/ci.yml is no longer
justified: re-assess the advisories before changing the test.
"""

import pathlib
import re
import unittest

SRC = pathlib.Path(__file__).resolve().parent.parent / "src" / "novuspipeline"

# Chroma entry points that expose or rely on the vulnerable server-side code paths.
FORBIDDEN = {
    r"\bchromadb\.HttpClient\b": "Chroma HTTP client (implies a Chroma server)",
    r"\bchromadb\.AsyncHttpClient\b": "Chroma async HTTP client (implies a Chroma server)",
    r"\bchromadb\.CloudClient\b": "Chroma cloud client",
    r"\bchromadb\.server\b": "Chroma HTTP server",
    r"\bchromadb\.app\b": "Chroma FastAPI app",
    r"\bchromadb\.auth\b": "Chroma auth/RBAC providers",
    r"\bchromadb\.cli\b": "Chroma CLI (`chroma run`)",
    r"\bchroma_server_\w+": "Chroma server settings",
    r"\bchromadb\.utils\.embedding_functions\b": "Chroma model-loading embedding functions",
    r"\btrust_remote_code\b": "remote model code execution",
}


class ChromaUsageStaysEmbedded(unittest.TestCase):
    def test_no_chroma_server_auth_or_remote_code_paths(self):
        hits = []
        for path in SRC.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            for pattern, why in FORBIDDEN.items():
                for match in re.finditer(pattern, text):
                    line = text.count("\n", 0, match.start()) + 1
                    hits.append(f"{path.relative_to(SRC)}:{line}: {match.group(0)} ({why})")
        self.assertEqual(hits, [], "Chroma usage now reaches code covered by ignored advisories:\n" + "\n".join(hits))

    def test_collections_use_the_offline_embedding_function(self):
        text = (SRC / "ingest_rag.py").read_text(encoding="utf-8")
        self.assertIn("chromadb.PersistentClient(", text)
        calls = re.findall(r"client\.(?:get|create|get_or_create)_collection\((.*?)\)", text, re.S)
        self.assertTrue(calls)
        for args in calls:
            self.assertIn("embedding_function=ef", args, "every collection must pass the offline TF-IDF embedding function")


if __name__ == "__main__":
    unittest.main()
