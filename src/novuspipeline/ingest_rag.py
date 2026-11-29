"""
ingest_rag.py — the guideline store behind the RAG tools.

Keeps the modernization guidelines (the built-in corpus below plus any added with
`ingest_rag_document`) in a local SQLite file, embedded with an offline TF-IDF
function: no external service, no network calls, no extra dependencies. Retrieval
is an exact nearest-neighbour search, which is fast at this size (hundreds to a few
thousand documents).

Stores created by NovusPipeline 0.1.x (ChromaDB) are migrated on first use.

Usage:
    python -m novuspipeline.ingest_rag
"""

import hashlib
import json
import math
import os
import pathlib
import re
import sqlite3
import sys
import threading
from array import array
from collections import Counter
from collections.abc import Sequence
from contextlib import closing
from typing import Any, Literal, overload


def data_dir() -> str:
    """Per-user, writable tool data (installed packages may be read-only): NOVUS_DATA_DIR overrides."""
    if os.environ.get("NOVUS_DATA_DIR"):
        return os.environ["NOVUS_DATA_DIR"]
    from platformdirs import user_data_dir
    return user_data_dir("novuspipeline", appauthor=False)


# The guideline store belongs to the tool, not to whichever codebase the server
# is pointed at, so it lives in the user's data directory.
STORE_PATH = os.path.join(data_dir(), "guidelines.sqlite3")
# Where NovusPipeline 0.1.x kept its ChromaDB store; read once, for migration.
LEGACY_CHROMA_DIR = os.path.join(data_dir(), "chroma")
COLLECTION_NAME = "novus_guidelines"
EMBEDDING_DIM = 256
# Bump whenever tokenization/weighting changes: stored vectors built with a
# different version are re-embedded on first use (see get_collection).
EMBEDDING_VERSION = "tfidf_256_v2"

_TECH_STOP_WORDS = {
    "the", "a", "an", "is", "it", "in", "of", "to", "and", "or", "for",
    "on", "with", "be", "by", "at", "as", "this", "that", "from", "not",
    "use", "are", "was", "were", "has", "have", "do", "does",
    "its", "their", "if", "else", "then", "all", "each", "any"
}


def stable_token_index(token: str, dim: int) -> int:
    """Deterministic token -> dimension index, stable across processes/restarts.

    Python's builtin hash() is salted per-process (PYTHONHASHSEED), which would
    silently desync the embedding space between this ingest process and any later
    query process (server.py) against the same persistent guideline store.
    """
    digest = hashlib.md5(token.encode("utf-8")).hexdigest()
    return int(digest, 16) % dim


class TFIDFEmbeddingFunction:
    """
    Offline TF-IDF weighted embedding (256-dim). Zero network calls.
    Uses log-scaled TF, IDF over the documents embedded together, and neighborhood spreading.
    """

    def name(self) -> str:
        return "tfidf_256"

    def _tokenize(self, text: str) -> list[str]:
        # Split camelCase before lowercasing, otherwise the split can never match.
        text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower()
        tokens = re.findall(r"[a-z0-9]+", text)
        return [t for t in tokens if len(t) > 1 and t not in _TECH_STOP_WORDS]

    def _embed_single(self, doc: str, idf: dict[str, float]) -> list[float]:
        tokens = self._tokenize(doc)
        if not tokens:
            return [0.0] * EMBEDDING_DIM
        tf = Counter(tokens)
        total = len(tokens)
        vec = [0.0] * EMBEDDING_DIM
        for token, count in tf.items():
            weight = math.log(1 + count / total) * idf.get(token, 1.0)
            idx = stable_token_index(token, EMBEDDING_DIM)
            vec[idx] += weight
            vec[(idx + 1) % EMBEDDING_DIM] += weight * 0.3
            vec[(idx - 1) % EMBEDDING_DIM] += weight * 0.3
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def __call__(self, input: Sequence[str]) -> list[list[float]]:
        tokenized = [self._tokenize(doc) for doc in input]
        N = len(input)
        df: dict[str, int] = {}
        for tokens in tokenized:
            for token in set(tokens):
                df[token] = df.get(token, 0) + 1
        idf = {t: math.log((N + 1) / (df[t] + 1)) + 1.0 for t in df}
        return [self._embed_single(doc, idf) for doc in input]


# ---------------------------------------------------------------------------
# Enterprise Modernization Guideline Corpus (14 guidelines, 4 categories)
# ---------------------------------------------------------------------------

GUIDELINES = [
    # ---- Python ----
    {
        "id": "py-001",
        "title": "Python Type System Modernization",
        "category": "python",
        "content": """### Python Type System Modernization
- Always add type hints to function signatures using Python 3.10+ union syntax (`str | None` not `Optional[str]`).
- Enable `from __future__ import annotations` for forward references in Python 3.8-3.9 codebases.
- Use `TypeVar`, `Generic`, and `Protocol` for polymorphic code rather than loose `Any`.
- Run `mypy --strict` or `pyright` in CI to catch type regressions automatically.
- Replace bare `dict` and `list` with typed `dict[str, Any]` or dataclasses for structured payloads."""
    },
    {
        "id": "py-002",
        "title": "Python Library Modernization",
        "category": "python",
        "content": """### Python Library Modernization
- Replace `urllib`/`urllib2` with `httpx` (async-first) or `requests` (sync).
- Replace `optparse` with `argparse` or `typer` for CLI interfaces.
- Replace deprecated `os.popen`, `commands` with `subprocess.run` using `capture_output=True`.
- Replace `pickle` for IPC with `json`, `msgpack`, or `pydantic` serialization.
- Replace legacy `ConfigParser` with `pydantic-settings` with `.env` file support.
- Replace `print x` (Python 2) with `print(x)` and add structured logging with the `logging` module."""
    },
    {
        "id": "py-003",
        "title": "Python Async & Concurrency",
        "category": "python",
        "content": """### Python Async & Concurrency
- Convert blocking network I/O to async with `asyncio` + `httpx.AsyncClient` or `aiofiles`.
- Avoid `time.sleep` in async context; use `await asyncio.sleep(n)` instead.
- Use `asyncio.TaskGroup` (Python 3.11+) or `asyncio.gather` for parallel tasks.
- Replace thread-unsafe module-level globals with `contextvars.ContextVar`.
- Always handle `asyncio.CancelledError` by re-raising after cleanup; never swallow it.
- Use `async with asyncio.timeout(n)` (Python 3.11+) instead of `asyncio.wait_for` where possible."""
    },
    {
        "id": "py-004",
        "title": "Python Error Handling & Logging",
        "category": "python",
        "content": """### Python Error Handling & Logging
- Never use bare `except:` or `except Exception: pass` - always log or re-raise.
- Use structured logging (`structlog` or standard `logging` with JSON formatters) not bare `print`.
- Catch the most specific exception type; avoid catching `BaseException` unless intentional.
- Add context to error messages: `raise ValueError(f"Invalid config: {config!r}") from original_exc`.
- Use `contextlib.suppress(SpecificError)` for truly ignorable errors to signal intent clearly."""
    },
    # ---- TypeScript / JavaScript ----
    {
        "id": "ts-001",
        "title": "TypeScript Strict Mode & Type Safety",
        "category": "typescript",
        "content": """### TypeScript Strict Mode & Type Safety
- Enable `"strict": true` in `tsconfig.json` - this catches `null`, `undefined`, and implicit `any`.
- Replace `any` with precise types: interfaces, union types, or `unknown` + type guard.
- Use `satisfies` operator (TS 4.9+) for validated object literals without losing inference.
- Avoid type assertions (`as Type`) except at system boundaries; prefer type guards (`typeof`, `instanceof`).
- Model API responses with `zod` schemas and infer TypeScript types: `type User = z.infer<typeof UserSchema>`."""
    },
    {
        "id": "ts-002",
        "title": "JavaScript / TypeScript ES Modernization",
        "category": "typescript",
        "content": """### JavaScript / TypeScript ES Modernization
- Replace `var` with `const` (immutable) or `let` (mutable); never use `var`.
- Replace callback-style async with `async/await` and Promises.
- Replace CommonJS `require()` with ES modules `import`/`export`.
- Replace `_.forEach`, `_.map` Lodash patterns with native array methods (`map`, `filter`, `reduce`).
- Replace string concatenation with template literals.
- Replace `arguments` object with rest parameters `(...args: string[])`.
- Use optional chaining `?.` and nullish coalescing `??` instead of verbose null guards."""
    },
    {
        "id": "ts-003",
        "title": "Frontend React / Component Modernization",
        "category": "typescript",
        "content": """### Frontend React & Component Modernization
- Replace class components with functional components using React Hooks (`useState`, `useEffect`).
- Replace lifecycle methods (`componentDidMount`) with `useEffect` using correct dependency arrays.
- Avoid `useEffect` for data fetching; prefer TanStack Query or SWR for server state.
- Replace prop drilling with React Context or Zustand for shared state.
- Memoize expensive computations with `useMemo`; memoize callbacks with `useCallback`.
- Add explicit TypeScript prop types to all components: `interface Props { ... }`."""
    },
    # ---- Security ----
    {
        "id": "sec-001",
        "title": "Path Security & File Access",
        "category": "security",
        "content": """### Path Security & File Access
- Always resolve and anchor file paths: `os.path.abspath(path).startswith(WORKSPACE_ROOT)`.
- Never pass raw user input to `open()`, `subprocess`, or `os.system` without sanitization.
- Use `pathlib.Path` for cross-platform path manipulation to avoid OS separator issues.
- Validate file extensions against an explicit allowlist before reading or executing.
- Set restrictive file permissions (`0o600` for secrets, `0o644` for read-only configs)."""
    },
    {
        "id": "sec-002",
        "title": "Input Validation & Injection Prevention",
        "category": "security",
        "content": """### Input Validation & Injection Prevention
- Validate all external inputs with `Pydantic` v2 (Python) or `Zod` (TypeScript) schemas at system boundaries.
- Never build SQL queries via string concatenation - always use parameterized queries or ORM query builders.
- Avoid `eval()`, `exec()`, `Function()`, or dynamic code execution with untrusted input.
- Sanitize HTML output to prevent XSS; use a library like `bleach` (Python) or `DOMPurify` (JS).
- Use command whitelists (`allowed_executables`) when executing subprocesses; never `shell=True` with user data."""
    },
    {
        "id": "sec-003",
        "title": "Authentication & Secrets Management",
        "category": "security",
        "content": """### Authentication & Secrets Management
- Never hardcode secrets, API keys, or credentials in source code - use environment variables or a secrets manager.
- Load secrets from `.env` files with `python-dotenv` (Python) or `dotenv` (Node) - never commit `.env` to Git.
- Use short-lived tokens (JWT with expiry) over long-lived API keys when possible.
- Hash passwords with `bcrypt` or `argon2`; never use `md5` or `sha1` for password storage.
- Rotate secrets regularly and audit access logs; use tools like HashiCorp Vault for production."""
    },
    # ---- Clean Code ----
    {
        "id": "clean-001",
        "title": "Logical Parity & Test-Driven Refactoring",
        "category": "clean_code",
        "content": """### Logical Parity & Test-Driven Refactoring
- Transformations must preserve complete functional behavior, return types, and side effects.
- Write or update unit tests before AND after code modernization (Red - Green - Refactor).
- Never suppress raw exceptions without structured logging and explicit intent documentation.
- Use mutation testing (`mutmut`, `stryker`) to validate test coverage quality, not just line coverage.
- Snapshot test output of pure functions to catch unintended behavioral changes during refactoring."""
    },
    {
        "id": "clean-002",
        "title": "API & Interface Design Principles",
        "category": "clean_code",
        "content": """### API & Interface Design Principles
- Follow the Single Responsibility Principle: each function/class/module should have one reason to change.
- Prefer explicit over implicit: function parameters over module-level globals.
- Avoid stringly-typed interfaces; use enums, literal types, or dataclasses for structured parameters.
- Design APIs to be additive: new optional parameters with defaults, never remove or rename existing ones.
- Document public APIs with docstrings including parameter types, return values, and example usage."""
    },
    {
        "id": "clean-003",
        "title": "Performance & Algorithmic Complexity",
        "category": "clean_code",
        "content": """### Performance & Algorithmic Complexity
- Replace O(n^2) nested loops over collections with O(n) hash map lookups where possible.
- Avoid repeated attribute access in hot loops: cache `obj.attr` to a local variable.
- Use generators and lazy evaluation for large data pipelines instead of materializing full lists.
- Profile before optimizing: use `cProfile` (Python) or `Clinic`/`perf` (Node.js) to identify bottlenecks.
- Batch database queries to avoid N+1 query problems; use `.select_related()`/`.prefetch_related()` in ORMs."""
    },
    {
        "id": "clean-004",
        "title": "Dependency Management & Versioning",
        "category": "clean_code",
        "content": """### Dependency Management & Versioning
- Pin all direct dependencies to exact or constrained versions in lock files (`poetry.lock`, `package-lock.json`).
- Audit dependencies for known CVEs: `pip-audit` (Python), `npm audit` (Node), `cargo audit` (Rust).
- Remove unused dependencies; track with `deptry` (Python) or `depcheck` (Node).
- Separate runtime vs dev dependencies explicitly (`pyproject.toml [dev]`, `devDependencies`).
- Use Renovate or Dependabot for automated, PR-driven dependency updates."""
    },
]


def _safe_print(text: str) -> None:
    """Progress output goes to stderr: under the MCP server, stdout is the JSON-RPC channel."""
    try:
        print(text, file=sys.stderr)
    except UnicodeEncodeError:
        print(text.encode("ascii", errors="replace").decode("ascii"), file=sys.stderr)


class GuidelineCollection:
    """
    The guideline store: one SQLite file holding each document, its metadata and its
    embedding. The methods and result shapes mirror the subset of the ChromaDB
    collection API that NovusPipeline used (`query`, `get`, `upsert`, `delete`,
    `count`, `metadata`), so callers did not change when ChromaDB was removed.

    Every call opens its own connection, so the object is safe to share between the
    server's worker threads; SQLite serializes writers across processes.
    """

    _write_lock = threading.Lock()

    def __init__(self, path: str) -> None:
        self.path = path
        self._ef = TFIDFEmbeddingFunction()

    # ------------------------------------------------------------------ plumbing

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=30)
        con.execute("PRAGMA busy_timeout = 30000")
        return con

    def _init_schema(self) -> None:
        with closing(self._connect()) as con, con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS guidelines (
                    id        TEXT PRIMARY KEY,
                    document  TEXT NOT NULL,
                    metadata  TEXT NOT NULL,
                    embedding BLOB NOT NULL
                );
                """
            )
            for key, value in _collection_metadata().items():
                con.execute("INSERT OR IGNORE INTO meta (key, value) VALUES (?, ?)", (key, value))

    @staticmethod
    def _pack(vector: Sequence[float]) -> bytes:
        return array("d", vector).tobytes()

    @staticmethod
    def _unpack(blob: bytes) -> list[float]:
        values = array("d")
        values.frombytes(blob)
        return values.tolist()

    def _write(self, rows: list[tuple[str, str, str, bytes]], con: sqlite3.Connection) -> None:
        con.executemany(
            "INSERT INTO guidelines (id, document, metadata, embedding) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET document = excluded.document, metadata = excluded.metadata, "
            "embedding = excluded.embedding",
            rows,
        )

    def _rows(self, documents: Sequence[str], metadatas: Sequence[dict[str, Any]] | None,
              ids: Sequence[str]) -> list[tuple[str, str, str, bytes]]:
        if len(ids) != len(documents) or (metadatas is not None and len(metadatas) != len(ids)):
            raise ValueError("ids, documents and metadatas must have the same length")
        metadatas = metadatas if metadatas is not None else [{} for _ in ids]
        vectors = self._ef(list(documents))  # one batch, as before: IDF spans the documents added together
        return [(i, d, json.dumps(m, sort_keys=True), self._pack(v))
                for i, d, m, v in zip(ids, documents, metadatas, vectors)]

    # ----------------------------------------------------------------- the API

    @property
    def metadata(self) -> dict[str, str]:
        with closing(self._connect()) as con:
            return dict(con.execute("SELECT key, value FROM meta"))

    def count(self) -> int:
        with closing(self._connect()) as con:
            return con.execute("SELECT COUNT(*) FROM guidelines").fetchone()[0]

    def upsert(self, ids: Sequence[str], documents: Sequence[str],
               metadatas: Sequence[dict[str, Any]] | None = None) -> None:
        rows = self._rows(documents, metadatas, ids)
        with self._write_lock, closing(self._connect()) as con, con:
            self._write(rows, con)

    def delete(self, ids: Sequence[str]) -> None:
        with self._write_lock, closing(self._connect()) as con, con:
            con.executemany("DELETE FROM guidelines WHERE id = ?", [(i,) for i in ids])

    def clear(self) -> None:
        with self._write_lock, closing(self._connect()) as con, con:
            con.execute("DELETE FROM guidelines")

    def get(self, ids: Sequence[str] | None = None, include: Sequence[str] | None = None) -> dict[str, list]:
        """Documents by id (in the order asked; unknown ids are skipped), or all of them."""
        with closing(self._connect()) as con:
            if ids is None:
                found = con.execute("SELECT id, document, metadata FROM guidelines ORDER BY rowid").fetchall()
            else:
                by_id = {}
                for i in ids:
                    row = con.execute("SELECT id, document, metadata FROM guidelines WHERE id = ?", (i,)).fetchone()
                    if row is not None:
                        by_id[i] = row
                found = list(by_id.values())
        return {"ids": [r[0] for r in found], "documents": [r[1] for r in found],
                "metadatas": [json.loads(r[2]) for r in found]}

    def query(self, query_texts: Sequence[str], n_results: int = 10, where: dict[str, Any] | None = None,
              include: Sequence[str] | None = None) -> dict[str, list]:
        """
        The `n_results` nearest documents for each query text, nearest first. Distances are
        squared L2 between unit vectors (2 - 2·cosine), as ChromaDB reported them, so
        `similarity_from_distance` turns them into cosine similarity.
        """
        field, wanted = _parse_where(where)
        with closing(self._connect()) as con:
            stored = con.execute("SELECT id, document, metadata, embedding FROM guidelines ORDER BY rowid").fetchall()
        candidates = []
        for gid, doc, meta_json, blob in stored:
            meta = json.loads(meta_json)
            if field is None or meta.get(field) == wanted:
                candidates.append((gid, doc, meta, self._unpack(blob)))
        result: dict[str, list] = {"ids": [], "documents": [], "metadatas": [], "distances": []}
        for q in self._ef(list(query_texts)):
            ranked = sorted(((sum((a - b) * (a - b) for a, b in zip(q, vec)), gid, doc, meta)
                             for gid, doc, meta, vec in candidates), key=lambda t: t[0])[:max(0, n_results)]
            result["ids"].append([r[1] for r in ranked])
            result["documents"].append([r[2] for r in ranked])
            result["metadatas"].append([r[3] for r in ranked])
            result["distances"].append([r[0] for r in ranked])
        return result

    # ------------------------------------------------------------- maintenance

    def reembed_if_stale(self) -> None:
        """Re-embed every document, keeping them all, when EMBEDDING_VERSION changed."""
        if self.metadata.get("embedding_version") == EMBEDDING_VERSION:
            return
        with self._write_lock, closing(self._connect()) as con, con:
            con.execute("BEGIN IMMEDIATE")
            found = con.execute("SELECT id, document, metadata FROM guidelines ORDER BY rowid").fetchall()
            if found:
                self._write(self._rows([r[1] for r in found], [json.loads(r[2]) for r in found],
                                       [r[0] for r in found]), con)
            for key, value in _collection_metadata().items():
                con.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))
        _safe_print(f"[NovusPipeline RAG] Re-embedded {len(found)} documents with {EMBEDDING_VERSION}.")


def _parse_where(where: dict[str, Any] | None) -> tuple[str | None, Any]:
    """The one filter NovusPipeline uses: equality on a single metadata field."""
    if not where:
        return None, None
    if len(where) != 1:
        raise ValueError(f"Unsupported filter: {where!r}")
    (field, cond), = where.items()
    if isinstance(cond, dict):
        if set(cond) != {"$eq"}:
            raise ValueError(f"Unsupported filter: {where!r}")
        cond = cond["$eq"]
    return field, cond


def read_legacy_chroma(chroma_dir: str) -> list[tuple[str, str, dict[str, Any]]] | None:
    """
    (id, document, metadata) for every guideline in a NovusPipeline 0.1.x ChromaDB
    store, read straight from its SQLite file (ChromaDB is not needed), or None when
    there is no such store or it cannot be read. The store is opened read-only and
    left as it is.
    """
    db = os.path.join(chroma_dir, "chroma.sqlite3")
    if not os.path.isfile(db):
        return None
    try:
        uri = pathlib.Path(os.path.abspath(db)).as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=30)) as con:
            rows = con.execute(
                """
                SELECT e.embedding_id, m.key, m.string_value, m.int_value, m.float_value, m.bool_value
                FROM collections c
                JOIN segments s ON s.collection = c.id AND s.scope = 'METADATA'
                JOIN embeddings e ON e.segment_id = s.id
                JOIN embedding_metadata m ON m.id = e.id
                WHERE c.name = ?
                ORDER BY e.id
                """,
                (COLLECTION_NAME,),
            ).fetchall()
    except sqlite3.Error as e:
        _safe_print(f"[NovusPipeline RAG] Could not read the old ChromaDB store at {chroma_dir}: {e}")
        return None
    docs: dict[str, dict[str, Any]] = {}
    for gid, key, s_val, i_val, f_val, b_val in rows:
        entry = docs.setdefault(gid, {"document": None, "metadata": {}})
        if key == "chroma:document":
            entry["document"] = s_val
        elif not key.startswith("chroma:"):
            if s_val is not None:
                entry["metadata"][key] = s_val
            elif b_val is not None:
                entry["metadata"][key] = bool(b_val)
            elif i_val is not None:
                entry["metadata"][key] = i_val
            else:
                entry["metadata"][key] = f_val
    return [(gid, e["document"], e["metadata"]) for gid, e in docs.items() if e["document"] is not None]


def _create_store(path: str) -> GuidelineCollection:
    """A new store at `path`, holding the guidelines of a 0.1.x ChromaDB store if there is one."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    legacy = read_legacy_chroma(LEGACY_CHROMA_DIR)
    if not legacy:
        store = GuidelineCollection(path)
        store._init_schema()
        return store
    # Build the migrated store next to the final path and move it into place, so a reader
    # (or a second process doing the same) never sees a half-filled store.
    tmp = f"{path}.migrating-{os.getpid()}-{threading.get_ident()}"
    staging = GuidelineCollection(tmp)
    staging._init_schema()
    staging.upsert(ids=[r[0] for r in legacy], documents=[r[1] for r in legacy], metadatas=[r[2] for r in legacy])
    os.replace(tmp, path)
    _safe_print(f"[NovusPipeline RAG] Migrated {len(legacy)} guidelines from the ChromaDB store at "
                f"{LEGACY_CHROMA_DIR}; it is no longer used and can be deleted.")
    return GuidelineCollection(path)


_STORE_LOCK = threading.Lock()


def store_usable() -> bool:
    """Whether the guideline store can be read (or, before first use, created). Read-only check."""
    if os.path.exists(STORE_PATH):
        try:
            uri = pathlib.Path(os.path.abspath(STORE_PATH)).as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=5)) as con:
                con.execute("SELECT COUNT(*) FROM guidelines").fetchone()
            return True
        except sqlite3.Error:
            return False
    parent = os.path.dirname(os.path.abspath(STORE_PATH))
    while not os.path.isdir(parent):
        up = os.path.dirname(parent)
        if up == parent:
            return False
        parent = up
    return os.access(parent, os.W_OK)


def _collection_metadata() -> dict:
    return {
        "description": "NovusPipeline Enterprise Modernization Guidelines",
        "embedding_dim": str(EMBEDDING_DIM),
        "embedding_version": EMBEDDING_VERSION,
    }


@overload
def get_collection(create: Literal[True]) -> GuidelineCollection: ...
@overload
def get_collection(create: bool = False) -> GuidelineCollection | None: ...


def get_collection(create: bool = False) -> GuidelineCollection | None:
    """
    The guideline store, or None if it does not exist and `create` is False. The first
    call after upgrading from 0.1.x migrates the old ChromaDB store. A store embedded
    with a different EMBEDDING_VERSION is re-embedded in place, keeping every document
    (including ones added via ingest_rag_document), so stored and query vectors can
    never silently disagree.
    """
    with _STORE_LOCK:
        if not os.path.exists(STORE_PATH):
            if not create and read_legacy_chroma(LEGACY_CHROMA_DIR) is None:
                return None
            store = _create_store(STORE_PATH)
        else:
            store = GuidelineCollection(STORE_PATH)
            store._init_schema()
    store.reembed_if_stale()
    return store


def ensure_seeded() -> GuidelineCollection:
    """The guideline store, seeding the built-in guidelines first if it is missing or empty."""
    collection = get_collection()
    if collection is None or collection.count() == 0:
        seed_rag_database(reset=False)
        collection = get_collection(create=True)
    return collection


def seed_rag_database(reset: bool = True) -> None:
    """
    Ingest the built-in guidelines into the local guideline store.

    Args:
        reset: If True, removes every document first (including added ones) for a clean slate.
    """
    _safe_print(f"[NovusPipeline RAG] Guideline store: {STORE_PATH}")
    collection = get_collection(create=True)

    if reset:
        collection.clear()
        _safe_print(f"[NovusPipeline RAG] Removed all documents from '{COLLECTION_NAME}'.")

    documents = [g["content"] for g in GUIDELINES]
    metadatas = [{"title": g["title"], "category": g["category"]} for g in GUIDELINES]
    ids = [g["id"] for g in GUIDELINES]

    collection.upsert(documents=documents, metadatas=metadatas, ids=ids)

    categories = sorted({g["category"] for g in GUIDELINES})
    _safe_print(f"[NovusPipeline RAG] Ingested {len(documents)} guidelines.")
    _safe_print(f"[NovusPipeline RAG] Categories: {', '.join(categories)}")
    _safe_print(f"[NovusPipeline RAG] IDs: {', '.join(ids)}")
    _safe_print("[NovusPipeline RAG] Done. Run ingest_rag.py again to refresh.")


def similarity_from_distance(distance: float) -> float:
    """
    Cosine similarity from the store's distance, which is *squared* L2 (as ChromaDB's was).
    Embeddings are unit vectors, so ||a - b||^2 = 2 - 2cos(a, b).
    """
    return max(0.0, 1.0 - distance / 2.0)


def verify_retrieval(query: str = "async python blocking io", n: int = 3) -> None:
    """Quick sanity check - query the freshly seeded collection."""
    col = ensure_seeded()
    results = col.query(query_texts=[query], n_results=n, include=["documents", "metadatas", "distances"])
    _safe_print(f"\n[NovusPipeline RAG] Retrieval check (query='{query}'):")
    for i, (doc, meta, dist) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ), 1):
        score = round(similarity_from_distance(dist), 3) if dist is not None else "N/A"
        preview = doc[:120].encode("ascii", errors="replace").decode("ascii")
        _safe_print(f"\n  [{i}] {meta['title']} (category={meta['category']}, score={score})")
        _safe_print(f"      {preview}...")


if __name__ == "__main__":
    seed_rag_database(reset=True)
    verify_retrieval("async python blocking io")
    verify_retrieval("typescript var const arrow function")
    verify_retrieval("path traversal sql injection input validation")
