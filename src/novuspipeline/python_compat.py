"""
python_compat.py — NovusPipeline: standard-library APIs that newer Pythons removed or deprecated

Code that ran for years breaks on a Python upgrade when it imports a module or calls a
function the new version no longer has (`imp` and `distutils` in 3.12, the "dead batteries"
`cgi`, `pipes`, `telnetlib` … in 3.13, `ast.Num` in 3.14). Neither the built-in rules nor
Ruff report these, so this module does, from the syntax tree:

- imports and aliases are resolved (`import collections as c; c.Mapping`,
  `from imp import reload`), so a match is the standard-library object, not a lookalike;
- code that already handles the removal is skipped: imports in a `try` whose handler
  catches ImportError (or AttributeError), and branches guarded by a `sys.version_info`
  (or `six.PY2`-style) check;
- every entry says when the API was removed (or deprecated) and what replaces it.

`apply_fixes` rewrites only uses that have an exactly equivalent replacement on every
Python 3 the project might still run (`collections.Mapping` -> `collections.abc.Mapping`,
`base64.encodestring` -> `base64.encodebytes`, `imp.reload` -> `importlib.reload`, …),
drops an import of a removed module once nothing uses it, and leaves everything else for
manual review. The table below was checked against CPython 3.11 to 3.14;
`tests/test_python_compat.py` re-checks it on whichever Python runs the tests.
"""

import ast
import re
import warnings
from dataclasses import dataclass
from typing import Any

LATEST = (3, 14)  # the newest Python the table covers
TABLE_VERSION = 1  # bump when the table changes, so codebase indexes are rebuilt


@dataclass(frozen=True)
class Api:
    name: str                              # dotted standard-library name
    replacement: str                       # what to use instead (for people)
    removed: tuple[int, int] | None = None
    deprecated: tuple[int, int] | None = None
    # Exactly equivalent replacement: (module, attribute); attribute None means the module itself.
    rewrite: tuple[str, str | None] | None = None
    single_arg_call: str = ""              # rewrite only `name(x)` calls, appending this argument
    module: bool = False                   # the entry is a whole module


def _mod(name: str, removed: tuple[int, int] | None, replacement: str,
         deprecated: tuple[int, int] | None = None, rewrite: str | None = None) -> Api:
    return Api(name, replacement, removed, deprecated, (rewrite, None) if rewrite else None, module=True)


_ABCS = ("Awaitable", "Coroutine", "AsyncIterable", "AsyncIterator", "AsyncGenerator", "Hashable", "Iterable",
         "Iterator", "Generator", "Reversible", "Sized", "Container", "Callable", "Collection", "Set",
         "MutableSet", "Mapping", "MutableMapping", "MappingView", "KeysView", "ItemsView", "ValuesView",
         "Sequence", "MutableSequence")

APIS: list[Api] = [
    # ---- modules removed (PEP 594 "dead batteries", PEP 632, …)
    _mod("asynchat", (3, 12), "asyncio"),
    _mod("asyncore", (3, 12), "asyncio"),
    _mod("distutils", (3, 12), "setuptools, packaging (versions), sysconfig, shutil"),
    _mod("imp", (3, 12), "importlib (importlib.reload, importlib.util.find_spec, importlib.import_module)"),
    _mod("smtpd", (3, 12), "aiosmtpd (third-party)"),
    _mod("aifc", (3, 13), "a third-party audio library (e.g. soundfile)"),
    _mod("audioop", (3, 13), "a third-party audio library (e.g. numpy, audioop-lts)"),
    _mod("cgi", (3, 13), "urllib.parse.parse_qs, email.message (multipart), html.escape"),
    _mod("cgitb", (3, 13), "logging and traceback"),
    _mod("chunk", (3, 13), "reading the chunk headers with struct"),
    _mod("crypt", (3, 13), "hashlib, or passlib / bcrypt (third-party)"),
    _mod("imghdr", (3, 13), "filetype or Pillow (third-party)"),
    _mod("mailcap", (3, 13), "mimetypes"),
    _mod("msilib", (3, 13), "a third-party MSI library"),
    _mod("nis", (3, 13), "a third-party NIS library"),
    _mod("nntplib", (3, 13), "a third-party NNTP library"),
    _mod("ossaudiodev", (3, 13), "a third-party audio library"),
    _mod("pipes", (3, 13), "subprocess, shlex.quote"),
    _mod("sndhdr", (3, 13), "filetype (third-party)"),
    _mod("spwd", (3, 13), "python-pam (third-party)"),
    _mod("sunau", (3, 13), "a third-party audio library"),
    _mod("telnetlib", (3, 13), "telnetlib3 or Exscript (third-party)"),
    _mod("uu", (3, 13), "base64 / binascii"),
    _mod("xdrlib", (3, 13), "struct"),
    _mod("lib2to3", (3, 13), "ast, or libcst / parso (third-party)"),
    _mod("tkinter.tix", (3, 13), "tkinter.ttk"),
    _mod("binhex", (3, 11), "base64 / binascii"),
    _mod("formatter", (3, 10), "string formatting by hand"),
    _mod("parser", (3, 10), "ast"),
    _mod("symbol", (3, 10), "ast"),
    _mod("dummy_threading", (3, 9), "threading"),
    _mod("_dummy_thread", (3, 9), "_thread"),
    _mod("macpath", (3, 8), "os.path"),
    # ---- modules deprecated
    _mod("xml.etree.cElementTree", None, "xml.etree.ElementTree (uses the C accelerator itself)",
         deprecated=(3, 3), rewrite="xml.etree.ElementTree"),
    _mod("sre_compile", None, "re", deprecated=(3, 11)),
    _mod("sre_parse", None, "re", deprecated=(3, 11)),
    _mod("sre_constants", None, "re", deprecated=(3, 11)),
    # ---- attributes removed, with an exact replacement
    *[Api(f"collections.{n}", f"collections.abc.{n}", (3, 10), (3, 3), ("collections.abc", n)) for n in _ABCS],
    Api("base64.encodestring", "base64.encodebytes", (3, 9), (3, 1), ("base64", "encodebytes")),
    Api("base64.decodestring", "base64.decodebytes", (3, 9), (3, 1), ("base64", "decodebytes")),
    Api("os.errno", "the errno module", (3, 7), None, ("errno", None)),
    Api("imp.reload", "importlib.reload", (3, 12), (3, 4), ("importlib", "reload")),
    Api("pipes.quote", "shlex.quote", (3, 13), (3, 11), ("shlex", "quote")),
    Api("configparser.SafeConfigParser", "configparser.ConfigParser", (3, 12), (3, 2),
        ("configparser", "ConfigParser")),
    Api("cgi.escape", "html.escape(s, quote=False)", (3, 8), (3, 2), ("html", "escape"),
        single_arg_call="quote=False"),
    # ---- attributes removed, replaced by hand
    Api("collections.ByteString", "bytes | bytearray | memoryview, or collections.abc.Buffer", (3, 10), (3, 3)),
    Api("time.clock", "time.perf_counter (wall time) or time.process_time (CPU time)", (3, 8), (3, 3)),
    Api("platform.linux_distribution", "platform.freedesktop_os_release, or distro (third-party)", (3, 8), (3, 5)),
    Api("platform.dist", "platform.freedesktop_os_release, or distro (third-party)", (3, 8), (3, 5)),
    Api("fractions.gcd", "math.gcd (its result is never negative, unlike fractions.gcd)", (3, 9), (3, 5)),
    Api("sys.setcheckinterval", "sys.setswitchinterval (seconds, not bytecodes)", (3, 9), (3, 2)),
    Api("sys.getcheckinterval", "sys.getswitchinterval", (3, 9), (3, 2)),
    Api("plistlib.readPlist", "plistlib.load", (3, 9), (3, 4)),
    Api("plistlib.writePlist", "plistlib.dump", (3, 9), (3, 4)),
    Api("plistlib.readPlistFromBytes", "plistlib.loads", (3, 9), (3, 4)),
    Api("plistlib.writePlistToBytes", "plistlib.dumps", (3, 9), (3, 4)),
    Api("plistlib.Data", "bytes", (3, 9), (3, 4)),
    Api("asyncio.Task.current_task", "asyncio.current_task", (3, 9), (3, 7)),
    Api("asyncio.Task.all_tasks", "asyncio.all_tasks", (3, 9), (3, 7)),
    Api("inspect.getargspec", "inspect.signature or inspect.getfullargspec", (3, 11), (3, 0)),
    Api("inspect.formatargspec", "inspect.signature", (3, 11), (3, 5)),
    Api("asyncio.coroutine", "async def", (3, 11), (3, 8)),
    *[Api(f"gettext.{n}", "the function without the l prefix (it returns str)", (3, 11), (3, 8))
      for n in ("lgettext", "ldgettext", "lngettext", "ldngettext")],
    Api("gettext.bind_textdomain_codeset", "nothing: translations are always str", (3, 11), (3, 8)),
    *[Api(f"binascii.{n}", "base64 / binascii", (3, 11), (3, 9))
      for n in ("a2b_hqx", "b2a_hqx", "rlecode_hqx", "rledecode_hqx")],
    Api("locale.format", "locale.format_string", (3, 12), (3, 7)),
    Api("ssl.wrap_socket", "ssl.SSLContext.wrap_socket (ssl.create_default_context())", (3, 12), (3, 7)),
    Api("ssl.match_hostname", "nothing: SSLContext.check_hostname does it", (3, 12), (3, 7)),
    Api("ssl.RAND_pseudo_bytes", "os.urandom or ssl.RAND_bytes", (3, 12), (3, 6)),
    Api("pkgutil.ImpImporter", "importlib.machinery", (3, 12), (3, 3)),
    Api("pkgutil.ImpLoader", "importlib.machinery", (3, 12), (3, 3)),
    Api("importlib.find_loader", "importlib.util.find_spec", (3, 12), (3, 4)),
    Api("importlib.util.set_package", "nothing: the import system sets __package__", (3, 12), (3, 4)),
    Api("importlib.util.set_loader", "nothing: the import system sets __loader__", (3, 12), (3, 4)),
    Api("importlib.util.module_for_loader", "importlib.abc.Loader.exec_module", (3, 12), (3, 4)),
    Api("sqlite3.OptimizedUnicode", "str", (3, 12), (3, 10)),
    Api("sqlite3.enable_shared_cache", "a URI with ?cache=shared", (3, 12), (3, 10)),
    Api("unittest.findTestCases", "unittest.TestLoader().loadTestsFromModule", (3, 13), (3, 11)),
    Api("unittest.makeSuite", "unittest.TestLoader().loadTestsFromTestCase", (3, 13), (3, 11)),
    Api("unittest.getTestCaseNames", "unittest.TestLoader().getTestCaseNames", (3, 13), (3, 11)),
    Api("locale.resetlocale", "locale.setlocale(locale.LC_ALL, '')", (3, 13), (3, 11)),
    Api("typing.io", "typing (typing.IO, typing.TextIO, typing.BinaryIO)", (3, 13), (3, 8)),
    Api("typing.re", "typing (typing.Pattern, typing.Match) or re", (3, 13), (3, 8)),
    *[Api(f"ast.{n}", "ast.Constant", (3, 14), (3, 8)) for n in ("Num", "Str", "Bytes", "NameConstant", "Ellipsis")],
    *[Api(f"asyncio.{n}", "nothing: the event loop watches child processes itself", (3, 14), (3, 12))
      for n in ("AbstractChildWatcher", "SafeChildWatcher", "FastChildWatcher", "ThreadedChildWatcher",
                "MultiLoopChildWatcher", "PidfdChildWatcher", "get_child_watcher", "set_child_watcher")],
    Api("pkgutil.find_loader", "importlib.util.find_spec", (3, 14), (3, 12)),
    Api("pkgutil.get_loader", "importlib.util.find_spec", (3, 14), (3, 12)),
    Api("sqlite3.version", "sqlite3.sqlite_version (the SQLite library's version)", (3, 14), (3, 12)),
    Api("sqlite3.version_info", "sqlite3.sqlite_version_info", (3, 14), (3, 12)),
    Api("urllib.request.URLopener", "urllib.request.urlopen", (3, 14), (3, 3)),
    Api("urllib.request.FancyURLopener", "urllib.request.urlopen", (3, 14), (3, 3)),
    Api("importlib.abc.ResourceReader", "importlib.resources.abc.TraversableResources", (3, 14), (3, 12)),
    Api("importlib.abc.Traversable", "importlib.resources.abc.Traversable (3.11+)", (3, 14), (3, 12)),
    Api("importlib.abc.TraversableResources", "importlib.resources.abc.TraversableResources (3.11+)",
        (3, 14), (3, 12)),
    Api("pty.master_open", "pty.openpty", (3, 14), (3, 12)),
    Api("pty.slave_open", "pty.openpty", (3, 14), (3, 12)),
    # ---- attributes deprecated, with an exact replacement
    Api("logging.warn", "logging.warning", None, (3, 3), ("logging", "warning")),
    Api("threading.currentThread", "threading.current_thread", None, (3, 10), ("threading", "current_thread")),
    Api("threading.activeCount", "threading.active_count", None, (3, 10), ("threading", "active_count")),
    # ---- attributes deprecated, replaced by hand
    Api("datetime.datetime.utcnow", "datetime.datetime.now(datetime.timezone.utc) (returns an aware datetime)",
        None, (3, 12)),
    Api("datetime.datetime.utcfromtimestamp",
        "datetime.datetime.fromtimestamp(ts, datetime.timezone.utc) (returns an aware datetime)", None, (3, 12)),
    Api("locale.getdefaultlocale", "locale.setlocale(locale.LC_ALL, '') then locale.getlocale()", None, (3, 11)),
    Api("collections.abc.ByteString", "bytes | bytearray | memoryview, or collections.abc.Buffer", None, (3, 12)),
    Api("typing.ByteString", "bytes | bytearray | memoryview, or collections.abc.Buffer", None, (3, 9)),
    Api("codecs.open", "open() with encoding=", None, (3, 14)),
    Api("asyncio.iscoroutinefunction", "inspect.iscoroutinefunction", None, (3, 14)),
    Api("asyncio.get_event_loop_policy", "asyncio.run / asyncio.Runner with loop_factory", None, (3, 14)),
    Api("asyncio.set_event_loop_policy", "asyncio.run / asyncio.Runner with loop_factory", None, (3, 14)),
]
BY_NAME: dict[str, Api] = {a.name: a for a in APIS}
_MODULES = {a.name for a in APIS if a.module}


def _version(v: tuple[int, int] | None) -> str:
    return f"{v[0]}.{v[1]}" if v else ""


def _module_entry(dotted_module: str) -> Api | None:
    """The removed/deprecated module that `dotted_module` is, or is inside of."""
    for name in _MODULES:
        if dotted_module == name or dotted_module.startswith(name + "."):
            return BY_NAME[name]
    return None


# ---------------------------------------------------------------------------- analysis

_GUARD_ERRORS = {"ImportError", "ModuleNotFoundError", "AttributeError"}
_VERSION_SIGNS = {"version_info", "hexversion", "version", "PY2", "PY3", "PY34", "PY35", "PY36", "PY37"}


def _is_version_check(test: ast.AST) -> bool:
    """`sys.version_info < (3, 4)`, `six.PY2`, `if PY3:` …"""
    return any((isinstance(n, ast.Name) and n.id in _VERSION_SIGNS)
               or (isinstance(n, ast.Attribute) and n.attr in _VERSION_SIGNS) for n in ast.walk(test))


@dataclass
class _Binding:
    module: str          # dotted path the name stands for ("collections", "datetime.datetime")
    node: ast.stmt       # the import statement that binds it


class _Scan:
    """One pass over a file's syntax tree: imported names, other bindings, guarded code, candidate uses."""

    def __init__(self, tree: ast.Module, source: str) -> None:
        self.tree, self.source = tree, source
        self.bindings: dict[str, _Binding] = {}
        self.rebound: set[str] = set()  # names also bound by something other than an import
        self.calls: dict[int, ast.Call] = {}  # id(call.func) -> call
        self.guarded: set[int] = set()
        guards: list[ast.AST] = []
        inner: set[int] = set()  # Attribute nodes that are part of a longer chain
        self._candidates: list[ast.AST] = []
        for node in ast.walk(tree):  # breadth-first: an outer node comes before the nodes inside it
            if isinstance(node, ast.Attribute):
                if isinstance(node.value, ast.Attribute):
                    inner.add(id(node.value))
                if id(node) not in inner and isinstance(node.ctx, ast.Load):
                    self._candidates.append(node)
            elif isinstance(node, ast.Name):
                if not isinstance(node.ctx, ast.Load):
                    self.rebound.add(node.id)
            elif isinstance(node, ast.Call):
                self.calls[id(node.func)] = node
            elif isinstance(node, ast.Import):
                self._candidates.append(node)
                for a in node.names:
                    self._bind(a.asname or a.name.split(".")[0], a.name if a.asname else a.name.split(".")[0], node)
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    self._candidates.append(node)
                    for a in node.names:
                        if a.name != "*":
                            self._bind(a.asname or a.name, f"{node.module}.{a.name}", node)
            elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                self.rebound.add(node.name)
            elif isinstance(node, ast.arg):
                self.rebound.add(node.arg)
            elif isinstance(node, ast.ExceptHandler):
                if node.name:
                    self.rebound.add(node.name)
            elif isinstance(node, ast.Global | ast.Nonlocal):
                self.rebound.update(node.names)
            elif isinstance(node, ast.MatchAs | ast.MatchStar):
                if node.name:
                    self.rebound.add(node.name)
            elif isinstance(node, ast.Try | ast.TryStar):
                caught = set()
                for h in node.handlers:
                    for t in (h.type.elts if isinstance(h.type, ast.Tuple) else [h.type]) if h.type else []:
                        caught.add(t.id if isinstance(t, ast.Name) else t.attr if isinstance(t, ast.Attribute) else "")
                if caught & _GUARD_ERRORS:
                    guards.extend([*node.body, *node.handlers])
            elif isinstance(node, ast.If | ast.IfExp) and _is_version_check(node.test):
                guards.append(node)
        for g in guards:
            self.guarded.update(id(n) for n in ast.walk(g))

    def _bind(self, name: str, module: str, node: ast.stmt) -> None:
        old = self.bindings.get(name)
        if old is not None and old.module != module:
            self.rebound.add(name)  # imported from two places: ambiguous
        self.bindings[name] = _Binding(module, node)

    def resolve(self, node: ast.AST) -> str | None:
        """Dotted standard-library path an expression like `c.Mapping` stands for, if known."""
        parts: list[str] = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name) or node.id in self.rebound or node.id not in self.bindings:
            return None
        return ".".join([self.bindings[node.id].module, *reversed(parts)])

    def uses(self) -> list[tuple[Api, ast.AST, str]]:
        """(entry, node, how) for every use of a listed API; `how` is import / from / attr."""
        found: list[tuple[Api, ast.AST, str]] = []
        for node in self._candidates:
            if id(node) in self.guarded:
                continue
            if isinstance(node, ast.Import):
                for a in node.names:
                    entry = _module_entry(a.name)
                    if entry:
                        found.append((entry, node, "import"))
            elif isinstance(node, ast.ImportFrom):
                entry = _module_entry(node.module or "")
                if entry:
                    found.append((entry, node, "from"))
                    continue
                for a in node.names:
                    api = BY_NAME.get(f"{node.module}.{a.name}")
                    if api:
                        found.append((api, node, "from"))
            else:
                # The outermost node of a chain `a.b.c.d`: report its longest listed prefix, once.
                chain: ast.AST = node
                while isinstance(chain, ast.Attribute):
                    path = self.resolve(chain)
                    if path is None:
                        break
                    if path in BY_NAME:
                        if path not in _MODULES:
                            found.append((BY_NAME[path], chain, "attr"))
                        break
                    chain = chain.value
        return found


def _parse(code: str) -> ast.Module | None:
    try:
        with warnings.catch_warnings():  # invalid escapes etc. in the analyzed code are not ours to print
            warnings.simplefilter("ignore", SyntaxWarning)
            return ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _status(api: Api) -> str:
    if api.removed:
        return f"removed in Python {_version(api.removed)}"
    return f"deprecated since Python {_version(api.deprecated)}"


def scan(code: str, file_path: str = "", tree: ast.Module | None = None) -> list[dict[str, Any]]:
    """Uses of removed or deprecated standard-library APIs, one finding per (API, line).

    `tree` is `ast.parse(code)` when the caller already has it."""
    if file_path and not file_path.lower().endswith((".py", ".pyw")):
        return []
    tree = tree or _parse(code)
    if tree is None:
        return []
    lines = code.split("\n")
    found: dict[tuple[str, int], dict[str, Any]] = {}
    for api, node, _ in _Scan(tree, code).uses():
        line = getattr(node, "lineno", 0)
        smell = ("PY-REMOVED-" if api.removed else "PY-DEPRECATED-") + api.name
        found[(smell, line)] = {
            "smell_id": smell,
            "name": f"`{api.name}` {_status(api)}",
            "line_number": line,
            "line_content": lines[line - 1].strip() if 0 < line <= len(lines) else "",
            "category": "python",
            "severity": "CRITICAL" if api.removed else "MEDIUM",
            "rag_query": "Python standard library removed deprecated modules upgrade",
            "file_path": file_path,
            "fix": "safe" if api.rewrite else None,
            "source": "compat",
            "guideline": f"`{api.name}` was {_status(api)}. Use {api.replacement}."
                         + (" NovusPipeline rewrites it automatically (exact equivalent)." if api.rewrite else ""),
            "removed_in": _version(api.removed),
        }
    return sorted(found.values(), key=lambda f: (f["line_number"], f["smell_id"]))


# ---------------------------------------------------------------------------- rewriting

def _offsets(code: str) -> list[int]:
    """Character offset of the start of each line, numbered as the ast module numbers them."""
    starts, pos = [0], 0
    for m in re.finditer(r"\r\n|\r|\n", code):
        pos = m.end()
        starts.append(pos)
    return starts


class _Editor:
    def __init__(self, code: str) -> None:
        self.code = code
        self.lines = re.split(r"\r\n|\r|\n", code)
        self.starts = _offsets(code)
        self.edits: list[tuple[int, int, str]] = []

    def pos(self, line: int, col_bytes: int) -> int:
        text = self.lines[line - 1].encode("utf-8")[:col_bytes].decode("utf-8", errors="replace")
        return self.starts[line - 1] + len(text)

    def span(self, node: ast.AST) -> tuple[int, int]:
        return (self.pos(node.lineno, node.col_offset),  # type: ignore[attr-defined]
                self.pos(node.end_lineno, node.end_col_offset))  # type: ignore[attr-defined]

    def replace(self, start: int, end: int, text: str) -> bool:
        if any(s < end and start < e for s, e, _ in self.edits):
            return False  # overlaps an edit already made
        self.edits.append((start, end, text))
        return True

    def result(self) -> str:
        out = self.code
        for start, end, text in sorted(self.edits, reverse=True):
            out = out[:start] + text + out[end:]
        return out


def _ensure_imports(code: str, modules: list[str]) -> str:
    from .modernizer import _ensure_import
    for m in sorted(set(modules)):
        code = _ensure_import(code, f"import {m}")
    return code


def _import_from_text(module: str, names: list[tuple[str, str | None]]) -> str:
    return f"from {module} import " + ", ".join(f"{n} as {a}" if a and a != n else n for n, a in names)


def apply_fixes(code: str) -> tuple[str, list[str]]:
    """Rewrites uses that have an exactly equivalent replacement; returns (code, notes)."""
    tree = _parse(code)
    if tree is None:
        return code, []
    scan_ = _Scan(tree, code)
    editor = _Editor(code)
    needed: list[str] = []
    done: dict[str, int] = {}
    statements_done: set[int] = set()

    for api, node, how in scan_.uses():
        if how == "from":  # the statement may mix listed and unlisted names; it decides per name
            if id(node) not in statements_done:
                statements_done.add(id(node))
                for name in _rewrite_from(editor, node):  # type: ignore[arg-type]
                    done[name] = done.get(name, 0) + 1
        elif api.rewrite is None:
            continue
        elif how == "attr":
            if _rewrite_attr(scan_, editor, api, node, needed):
                done[api.name] = done.get(api.name, 0) + 1
        elif how == "import" and id(node) not in statements_done:
            statements_done.add(id(node))
            if _rewrite_import(editor, node, api):  # type: ignore[arg-type]
                done[api.name] = done.get(api.name, 0) + 1

    if not done:
        return code, []
    new = _ensure_imports(editor.result(), needed)
    # A removed module whose uses were all rewritten would still fail at its import.
    new = _drop_unused_removed_imports(new, {name.split(".")[0] for name in done})
    if _parse(new) is None:
        return code, []
    notes = ["Replaced standard-library APIs that newer Pythons removed or deprecated, with exact equivalents: "
             + ", ".join(f"`{name}` -> `{_target_text(BY_NAME[name])}` ({_status(BY_NAME[name])}, {count}x)"
                         for name, count in sorted(done.items())) + "."]
    return new, notes


def _target_text(api: Api) -> str:
    module, attr = api.rewrite  # type: ignore[misc]
    text = f"{module}.{attr}" if attr else module
    return text + (f"(..., {api.single_arg_call})" if api.single_arg_call else "")


def _rewrite_attr(scan_: _Scan, editor: _Editor, api: Api, node: ast.AST, needed: list[str]) -> bool:
    """`prefix.old` -> the replacement, keeping the prefix's alias when the module stays the same."""
    new_module, new_attr = api.rewrite  # type: ignore[misc]
    old_module, _, _ = api.name.rpartition(".")
    assert isinstance(node, ast.Attribute)
    prefix = ast.get_source_segment(scan_.source, node.value)
    if prefix is None or "\n" in prefix:
        return False
    imports: list[str] = []
    if new_module == old_module:
        text = f"{prefix}.{new_attr}"
    elif new_module.startswith(old_module + "."):
        text = f"{prefix}{new_module[len(old_module):]}.{new_attr}"
        imports.append(new_module)
    else:
        root = new_module.split(".")[0]
        bound = scan_.bindings.get(root)
        if root in scan_.rebound or (bound is not None and bound.module != root):
            return False  # the new module's name means something else in this file
        text = f"{new_module}.{new_attr}" if new_attr else new_module
        imports.append(new_module)
    start, end = editor.span(node)
    if api.single_arg_call:
        call = scan_.calls.get(id(node))
        if not (isinstance(call, ast.Call) and call.func is node and len(call.args) == 1 and not call.keywords
                and not isinstance(call.args[0], ast.Starred)):
            return False
        arg_end = editor.span(call.args[0])[1]
        if not (editor.replace(start, end, text) and editor.replace(arg_end, arg_end, f", {api.single_arg_call}")):
            return False
    elif not editor.replace(start, end, text):
        return False
    needed.extend(imports)
    return True


def _rewrite_from(editor: _Editor, node: ast.ImportFrom) -> list[str]:
    """`from M import a, b` with listed names -> one statement per target module; returns names moved."""
    start, end = editor.span(node)
    if "#" in editor.code[start:end] or "\\" in editor.code[start:end]:
        return []  # comments or continuations inside the statement: leave it to a person
    module_api = _module_entry(node.module or "")
    groups: dict[str, list[tuple[str, str | None]]] = {}
    plain_imports: list[str] = []
    moved: list[str] = []
    for a in node.names:
        api = BY_NAME.get(f"{node.module}.{a.name}")
        if api and api.rewrite and not api.single_arg_call:
            new_module, new_attr = api.rewrite
            bound = a.asname or a.name
            if new_attr is None:
                plain_imports.append(new_module if bound == new_module else f"{new_module} as {bound}")
            else:
                groups.setdefault(new_module, []).append((new_attr, bound))
            moved.append(api.name)
        elif module_api and module_api.rewrite:
            target = module_api.rewrite[0] + (node.module or "")[len(module_api.name):]
            groups.setdefault(target, []).append((a.name, a.asname))
            moved.append(module_api.name)
        else:
            groups.setdefault(node.module or "", []).append((a.name, a.asname))
    if not moved:
        return []
    line = editor.lines[node.lineno - 1]
    indent = re.match(r"[ \t]*", line).group(0)  # type: ignore[union-attr]
    # `if x: from collections import Mapping, OrderedDict` must stay on one line.
    alone = not editor.code[editor.starts[node.lineno - 1]:start].strip()
    statements = [_import_from_text(m, names) for m, names in groups.items()] + [f"import {p}" for p in plain_imports]
    if not editor.replace(start, end, (f"\n{indent}" if alone else "; ").join(statements)):
        return []
    return moved


def _rewrite_import(editor: _Editor, node: ast.Import, api: Api) -> bool:
    """`import old.mod as x` -> `import new.mod as x` (only with an alias: the bound name stays)."""
    start, end = editor.span(node)
    if "#" in editor.code[start:end] or "\\" in editor.code[start:end]:
        return False
    parts = []
    changed = False
    for a in node.names:
        entry = _module_entry(a.name)
        if entry is api and a.asname and api.rewrite:
            parts.append(f"{api.rewrite[0]}{a.name[len(api.name):]} as {a.asname}")
            changed = True
        else:
            parts.append(f"{a.name} as {a.asname}" if a.asname else a.name)
    return changed and editor.replace(start, end, "import " + ", ".join(parts))


def _drop_unused_removed_imports(code: str, modules: set[str]) -> str:
    """Deletes `import imp` (a removed module among `modules`) once nothing in the file uses the name."""
    tree = _parse(code)
    if tree is None:
        return code
    scan_ = _Scan(tree, code)
    loads = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    exported = _all_names(tree)
    editor = _Editor(code)
    for parent in ast.walk(tree):
        for field in ("body", "orelse", "finalbody"):
            body = getattr(parent, field, None)
            if not isinstance(body, list) or len(body) < 2:
                continue  # removing the only statement would leave an empty block
            for stmt in body:
                if not (isinstance(stmt, ast.Import) and len(stmt.names) == 1) or id(stmt) in scan_.guarded:
                    continue
                a = stmt.names[0]
                entry = _module_entry(a.name)
                name = a.asname or a.name.split(".")[0]
                if not entry or not entry.removed or entry.name not in modules or name in loads or name in exported:
                    continue
                start, end = editor.span(stmt)
                line_start = editor.starts[stmt.lineno - 1]
                last = stmt.end_lineno or stmt.lineno
                line_end = editor.starts[last] if last < len(editor.starts) else len(code)
                if code[line_start:start].strip() or code[end:line_end].strip():
                    continue  # shares its line with other code (`import imp; x = 1`)
                editor.replace(line_start, line_end, "")
    return editor.result()


def _all_names(tree: ast.Module) -> set[str]:
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets) \
                and isinstance(node.value, ast.List | ast.Tuple):
            return {e.value for e in node.value.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
    return set()
