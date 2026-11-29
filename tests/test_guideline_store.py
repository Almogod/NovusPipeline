"""
The guideline store (ingest_rag.GuidelineCollection): the SQLite store that replaced
ChromaDB, its retrieval, and the one-time migration of a NovusPipeline 0.1.x ChromaDB store.
"""

import contextlib
import io
import os
import pathlib
import sqlite3
import subprocess
import sys
import tempfile
import threading
import tomllib
import unittest
from typing import ClassVar
from unittest import mock

os.environ.setdefault("NOVUS_DATA_DIR", tempfile.mkdtemp(prefix="novus-test-data-"))

from novuspipeline import ingest_rag

ROOT = pathlib.Path(__file__).resolve().parent.parent


def write_legacy_chroma(chroma_dir: str, docs, collection: str = ingest_rag.COLLECTION_NAME, extra=()) -> str:
    """
    A ChromaDB 1.x SQLite file with the tables and columns the migration reads (the layout
    of a store created by NovusPipeline 0.1.x). `docs` is [(id, document, metadata)];
    `extra` adds documents to another collection, which the migration must ignore.
    """
    os.makedirs(chroma_dir, exist_ok=True)
    path = os.path.join(chroma_dir, "chroma.sqlite3")
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE collections (id TEXT PRIMARY KEY, name TEXT, dimension INTEGER, database_id TEXT,
                                  config_json_str TEXT, schema_str TEXT);
        CREATE TABLE segments (id TEXT PRIMARY KEY, type TEXT, scope TEXT, collection TEXT);
        CREATE TABLE embeddings (id INTEGER PRIMARY KEY, segment_id TEXT, embedding_id TEXT, seq_id BLOB,
                                 created_at TIMESTAMP);
        CREATE TABLE embedding_metadata (id INTEGER, key TEXT, string_value TEXT, int_value INTEGER,
                                         float_value REAL, bool_value INTEGER);
        """
    )
    row = 0
    for n, (name, items) in enumerate([(collection, docs), ("someone_else", extra)]):
        con.execute("INSERT INTO collections (id, name) VALUES (?, ?)", (f"c{n}", name))
        con.execute("INSERT INTO segments VALUES (?, 'urn:chroma:segment/vector/hnsw-local-persisted', 'VECTOR', ?)",
                    (f"v{n}", f"c{n}"))
        con.execute("INSERT INTO segments VALUES (?, 'urn:chroma:segment/metadata/sqlite', 'METADATA', ?)",
                    (f"m{n}", f"c{n}"))
        for gid, document, metadata in items:
            row += 1
            con.execute("INSERT INTO embeddings (id, segment_id, embedding_id) VALUES (?, ?, ?)", (row, f"m{n}", gid))
            con.execute("INSERT INTO embedding_metadata (id, key, string_value) VALUES (?, 'chroma:document', ?)",
                        (row, document))
            for key, value in metadata.items():
                column = {str: "string_value", bool: "bool_value", int: "int_value", float: "float_value"}[type(value)]
                con.execute(f"INSERT INTO embedding_metadata (id, key, {column}) VALUES (?, ?, ?)", (row, key, value))
    con.commit()
    con.close()
    return path


class StoreTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dir = self._tmp.name
        self.legacy_dir = os.path.join(self.dir, "chroma")
        for patcher in (mock.patch.object(ingest_rag, "STORE_PATH", os.path.join(self.dir, "guidelines.sqlite3")),
                        mock.patch.object(ingest_rag, "LEGACY_CHROMA_DIR", self.legacy_dir)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self._tmp.cleanup)
        self.quiet = contextlib.redirect_stderr(io.StringIO())
        self.quiet.__enter__()
        self.addCleanup(self.quiet.__exit__, None, None, None)


class GuidelineStoreTests(StoreTestCase):
    def test_missing_store_is_none_until_created(self):
        self.assertIsNone(ingest_rag.get_collection())
        self.assertFalse(os.path.exists(ingest_rag.STORE_PATH))
        self.assertEqual(ingest_rag.get_collection(create=True).count(), 0)
        self.assertIsNotNone(ingest_rag.get_collection())

    def test_seed_query_and_category_filter(self):
        store = ingest_rag.ensure_seeded()
        self.assertEqual(store.count(), len(ingest_rag.GUIDELINES))
        hits = store.query(query_texts=["async python blocking io"], n_results=3)
        self.assertEqual(hits["ids"][0][0], "py-003")
        self.assertEqual(hits["distances"][0], sorted(hits["distances"][0]))
        self.assertEqual(len(hits["documents"][0]), 3)
        sec = store.query(query_texts=["input validation"], n_results=10, where={"category": {"$eq": "security"}})
        self.assertEqual({m["category"] for m in sec["metadatas"][0]}, {"security"})
        self.assertEqual(len(sec["ids"][0]), 3)
        self.assertEqual(store.query(query_texts=["x"], n_results=5, where={"category": "none-such"})["ids"], [[]])

    def test_distance_is_squared_l2_of_unit_vectors(self):
        store = ingest_rag.get_collection(create=True)
        store.upsert(ids=["a"], documents=["decimal money rounding"], metadatas=[{"title": "a", "category": "x"}])
        same = store.query(query_texts=["decimal money rounding"], n_results=1)["distances"][0][0]
        self.assertAlmostEqual(same, 0.0, places=9)
        self.assertAlmostEqual(ingest_rag.similarity_from_distance(same), 1.0, places=9)
        unrelated = store.query(query_texts=["zzz"], n_results=1)["distances"][0][0]
        self.assertAlmostEqual(unrelated, 2.0, places=9)  # orthogonal: no shared tokens, cosine 0
        self.assertAlmostEqual(ingest_rag.similarity_from_distance(unrelated), 0.0, places=9)
        empty = store.query(query_texts=[""], n_results=1)["distances"][0][0]
        self.assertAlmostEqual(empty, 1.0, places=9)  # no tokens: a zero query vector

    def test_upsert_replaces_get_keeps_order_delete_and_clear(self):
        store = ingest_rag.get_collection(create=True)
        store.upsert(ids=["b", "a"], documents=["two", "one"], metadatas=[{"n": 2}, {"n": 1, "flag": True}])
        store.upsert(ids=["a"], documents=["one, revised"], metadatas=[{"n": 1.5}])
        self.assertEqual(store.count(), 2)
        got = store.get(ids=["a", "missing", "b"])
        self.assertEqual(got["ids"], ["a", "b"])
        self.assertEqual(got["documents"], ["one, revised", "two"])
        self.assertEqual(got["metadatas"], [{"n": 1.5}, {"n": 2}])
        self.assertEqual(store.get()["ids"], ["b", "a"])
        store.delete(ids=["b", "missing"])
        self.assertEqual(store.get()["ids"], ["a"])
        store.clear()
        self.assertEqual(store.count(), 0)

    def test_reset_removes_added_documents(self):
        ingest_rag.ensure_seeded().upsert(ids=["mine"], documents=["custom"], metadatas=[{"category": "x"}])
        ingest_rag.seed_rag_database(reset=True)
        store = ingest_rag.get_collection()
        self.assertEqual(store.get(ids=["mine"])["ids"], [])
        self.assertEqual(store.count(), len(ingest_rag.GUIDELINES))

    def test_mismatched_lengths_and_unsupported_filters_are_errors(self):
        store = ingest_rag.get_collection(create=True)
        with self.assertRaises(ValueError):
            store.upsert(ids=["a", "b"], documents=["only one"])
        for where in ({"category": {"$ne": "x"}}, {"category": "x", "title": "y"}):
            with self.assertRaises(ValueError):
                store.query(query_texts=["x"], where=where)

    def test_concurrent_writers_lose_nothing(self):
        store = ingest_rag.get_collection(create=True)
        errors = []

        def add(n):
            try:
                for i in range(10):
                    ingest_rag.GuidelineCollection(ingest_rag.STORE_PATH).upsert(
                        ids=[f"t{n}-{i}"], documents=[f"doc {n} {i}"], metadatas=[{"category": "x"}])
            except Exception as e:  # pragma: no cover - reported below
                errors.append(e)

        threads = [threading.Thread(target=add, args=(n,)) for n in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(store.count(), 80)


class LegacyChromaMigrationTests(StoreTestCase):
    DOCS: ClassVar[list] = [
        ("py-002", "Overridden built-in: prefer httpx.", {"title": "Mine", "category": "python"}),
        ("fin-001", "Represent money as Decimal.", {"title": "Money", "category": "fintech", "priority": 2,
                                                   "weight": 0.5, "strict": True}),
    ]

    def test_first_read_migrates_and_leaves_the_old_store_untouched(self):
        db = write_legacy_chroma(self.legacy_dir, self.DOCS, extra=[("other", "not ours", {"category": "x"})])
        before = pathlib.Path(db).read_bytes()
        store = ingest_rag.get_collection()  # create=False: an upgraded install's first query
        self.assertIsNotNone(store)
        self.assertEqual(store.get()["ids"], ["py-002", "fin-001"])
        self.assertEqual(store.get(ids=["fin-001"])["metadatas"],
                         [{"title": "Money", "category": "fintech", "priority": 2, "weight": 0.5, "strict": True}])
        self.assertEqual(store.query(query_texts=["money decimal"], n_results=1)["ids"], [["fin-001"]])
        self.assertEqual(pathlib.Path(db).read_bytes(), before)
        self.assertNotIn("Migrated", self._migrate_again())

    def _migrate_again(self) -> str:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            ingest_rag.get_collection()
        return err.getvalue()

    def test_migrated_store_is_not_reseeded_over(self):
        write_legacy_chroma(self.legacy_dir, self.DOCS)
        store = ingest_rag.ensure_seeded()  # not empty after migration: the user's set is kept as is
        self.assertEqual(store.count(), 2)
        self.assertEqual(store.get(ids=["py-002"])["documents"], ["Overridden built-in: prefer httpx."])

    def test_unreadable_old_store_starts_fresh_and_is_kept(self):
        os.makedirs(self.legacy_dir)
        bad = pathlib.Path(self.legacy_dir, "chroma.sqlite3")
        bad.write_bytes(b"this is not a sqlite database")
        store = ingest_rag.ensure_seeded()
        self.assertEqual(store.count(), len(ingest_rag.GUIDELINES))
        self.assertEqual(bad.read_bytes(), b"this is not a sqlite database")

    def test_old_store_without_our_collection_starts_fresh(self):
        write_legacy_chroma(self.legacy_dir, [], extra=[("other", "not ours", {})])
        self.assertEqual(ingest_rag.ensure_seeded().count(), len(ingest_rag.GUIDELINES))


class NoChromaDependencyTests(unittest.TestCase):
    def test_chromadb_is_not_a_dependency(self):
        deps = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
        self.assertFalse([d for d in deps if d.lower().startswith("chromadb")])

    def test_server_and_store_work_with_chromadb_unavailable(self):
        script = (
            "import sys; sys.modules['chromadb'] = None\n"
            "from novuspipeline import server\n"
            "print(server.search_rag_by_id('sec-002').splitlines()[0])\n"
        )
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as data:
            env = {**os.environ, "NOVUS_DATA_DIR": data}
            done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=300)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("sec-002", done.stdout)


if __name__ == "__main__":
    unittest.main()
