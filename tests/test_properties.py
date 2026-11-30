"""
Property-based tests (Hypothesis): invariants that must hold for every input, not just the
examples elsewhere. The targets are where untrusted text enters: test commands, source code
in any state, and configuration files.

CI runs the "ci" profile (deterministic, so a failure reproduces); the weekly scheduled run
uses HYPOTHESIS_PROFILE=deep for many more random examples. A failure prints the smallest
failing input; add it to the relevant test as an explicit example once fixed.
"""
import ast
import contextlib
import os
import re
import sysconfig
import tempfile
import unittest
from unittest import mock

from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from novuspipeline import auth, code_graph, codebase_context, policy, python_compat, sandbox, standards
from novuspipeline.modernizer import CodeModernizer, LegacySmellDetector, mask_strings_and_comments
from novuspipeline.tools import testing
from test_server import WorkspaceTestCase  # also applies the test environment settings

settings.register_profile("ci", max_examples=120, deadline=None, derandomize=True, database=None,
                          suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
settings.register_profile("deep", max_examples=2000, deadline=None, database=None,
                          suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))


# --------------------------------------------------------------------------- inputs

def _stdlib_sources(limit: int = 300) -> list[str]:
    root = sysconfig.get_paths()["stdlib"]
    paths = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in ("site-packages", "test", "tests", "idlelib", "__pycache__"))
        paths += [os.path.join(dirpath, f) for f in sorted(filenames) if f.endswith(".py")]
    out = []
    for path in paths:
        try:
            if 500 < os.path.getsize(path) < 12_000:
                with open(path, encoding="utf-8") as f:
                    out.append(f.read())
        except (OSError, UnicodeDecodeError):
            continue
        if len(out) >= limit:
            break
    return out


STDLIB = _stdlib_sources()

LEGACY_LINES = [
    "print 'hello'", "print x, y", "except:", "except Exception, e:", "import urllib2", "from urllib2 import urlopen",
    "d.has_key(k)", "os.popen(cmd).read()", "x = '%s and %d' % (a, b)", "def f(a, b):", "    return a + b",
    "class Old:", "class New(object):", "    pass", "try:", "    x = 1", "pickle.loads(data)", "eval(text)",
    "subprocess.call(cmd, shell=True)", "requests.get(url, verify=False)", "time.sleep(5)", "async def g():",
    "    await x", "lambda x: x", "x = [i for i in range(10)]", "\"\"\"doc\"\"\"", "# comment", "", "@decorator",
    "with open(p) as f:", "    data = f.read()", "raise ValueError, 'bad'", "exec 'code'", "`x`", "u'unicode'",
    "0777", "x <> y", "if True:", "else:", "elif x:", "for i in xrange(10):", "    print i", "global g",
]
JS_LINES = [
    "var x = 1;", "var a = 1, b = 2;", "for (var i = 0; i < n; i++) {", "}", "function f() { var y = x; return y; }",
    "const z = require('z');", "let w = `t ${x} t`;", "// var not = 1;", "/* var c = 2; */", "'var s = 3';",
    "if (x) { var hoisted = 1; } else { hoisted = 2; }", "var re = /var\\//g;", "x => { var q; }", "class A {}",
]


@st.composite
def mutated_source(draw, corpus: list[str]) -> str:
    """A real source file, then up to three edits: delete or duplicate a span, insert junk, truncate."""
    code = draw(st.sampled_from(corpus))
    for _ in range(draw(st.integers(0, 3))):
        if not code:
            break
        i = draw(st.integers(0, len(code)))
        j = draw(st.integers(i, min(len(code), i + 200)))
        op = draw(st.sampled_from(["delete", "duplicate", "insert", "truncate"]))
        if op == "delete":
            code = code[:i] + code[j:]
        elif op == "duplicate":
            code = code[:j] + code[i:j] + code[j:]
        elif op == "insert":
            code = code[:i] + draw(st.sampled_from(["(", ")", ":", "\n    ", "'", '"""', "\\", "#", "\t", "\x00", "é"])) + code[i:]
        else:
            code = code[:i]
    return code


def lines_from(vocabulary: list[str]):
    return st.lists(st.sampled_from(vocabulary) | st.text(max_size=20), max_size=25).map("\n".join)


python_like = lines_from(LEGACY_LINES) | mutated_source(STDLIB) | st.sampled_from(STDLIB) | st.text(max_size=300)
script_like = lines_from(JS_LINES) | st.text(max_size=300)


# --------------------------------------------------------------------------- test commands

EXES = ["python", "python3", "py", "python.exe", "pytest", "node", "npm", "npx", "cargo", "go", "mvn", "gradle",
        "gradlew", "./gradlew", "npm.cmd", "bash", "sh", "rm", "curl", "/usr/bin/python", "C:\\Python\\python.exe"]
SAFE_ARGS = ["-m", "pytest", "unittest", "--version", "-V", "--test", "test", "t", "run", "test:unit", "jest",
             "vitest", "mocha", "-q", "-x", "tests", "tests/test_a.py", "-k", "name", "--maxfail=1", "-v"]
DANGEROUS_ARGS = ["/etc/passwd", "--basetemp=/tmp/x", "C:\\Windows", "c:/w", "~", "~/x", "..", "../x", "a/../b",
                  "--junitxml=../out.xml", "-exec", "-toolexec", "--config", "--script-shell", "-e", "--eval=1",
                  "-p", "-i", "plugin:goal", "exec:java", "-c", "import os", "x;y", "@/etc/x", "a=..\\b"]
ESCAPING = ["/etc/passwd", "--basetemp=/tmp/x", "C:\\Windows", "~/x", "../x", "a/../b", "--junitxml=../out.xml"]

argument = st.sampled_from(SAFE_ARGS + DANGEROUS_ARGS) | st.text(max_size=12)
command_args = st.tuples(st.sampled_from(EXES), st.lists(argument, max_size=8)).map(lambda t: [t[0], *t[1]])
# Commands the validator accepts, built directly (filtering random ones would discard almost all).
VALID_PREFIXES = [["python", "-m", "pytest"], ["python3", "-m", "unittest"], ["pytest"], ["node", "--test"],
                  ["npm", "test"], ["npm", "run", "test:unit"], ["npx", "jest"], ["cargo", "test"], ["go", "test"],
                  ["mvn", "test"], ["gradle", "test"]]
plain_arg = st.sampled_from(["-q", "-x", "-v", "tests", "tests/test_a.py", "-k", "name", "--maxfail=1", "src/pkg"])
valid_command = st.tuples(st.sampled_from(VALID_PREFIXES), st.lists(plain_arg, max_size=5)).map(lambda t: [*t[0], *t[1]])


def escapes_project(arg: str) -> bool:
    """Independent oracle: some piece of `arg` is an absolute path, a home path or has a `..` component."""
    for piece in [*re.split(r"""[=:,;\s"'@]""", arg), arg]:
        if piece.startswith(("/", "\\", "~")) or re.match(r"[A-Za-z]:[\\/]", piece):
            return True
        if ".." in re.split(r"[\\/]", piece):
            return True
    # a drive letter right after a separator, e.g. --out=C:\x (the split above removed the colon)
    return re.search(r"""(?:^|[=:,;\s"'@])[A-Za-z]:[\\/]""", arg) is not None


def runner(args: list[str]) -> str:
    exe = os.path.basename(args[0]).lower()
    for suffix in (".exe", ".cmd", ".bat"):
        exe = exe[:-len(suffix)] if exe.endswith(suffix) else exe
    return exe


class TestCommandValidation(unittest.TestCase):

    @given(command_args)
    @example(["python", "-c", "import os"])
    @example(["pytest", "--basetemp=/"])
    @example(["go", "test", "-exec=sh"])
    @example(["mvn", "exec:java", "test"])
    def test_accepted_commands_are_test_runners_that_stay_in_the_project(self, args):
        error = testing._validate_test_command(args)
        if error is not None:
            self.assertTrue(error.startswith("Error"))
            return
        self.assertFalse([a for a in args if escapes_project(a)], args)
        exe, rest = runner(args), args[1:]
        self.assertIn(exe, {"python", "python3", "py", "pytest", "node", "npm", "npx", "cargo", "go", "mvn",
                            "gradle", "gradlew"})
        if exe in ("python", "python3", "py"):
            self.assertTrue(rest[:2] in (["-m", "pytest"], ["-m", "unittest"]) or rest in (["--version"], ["-V"]), args)
        blocked = {"go": {"exec", "toolexec"}, "cargo": {"config"}, "npm": {"script-shell"},
                   "node": {"e", "eval", "p", "print", "i", "interactive"}}.get(exe, set())
        self.assertFalse([a for a in rest if a.startswith("-") and a.split("=", 1)[0].lstrip("-") in blocked], args)

    @given(valid_command, st.sampled_from(ESCAPING), st.integers(min_value=1, max_value=9))
    def test_adding_an_escaping_path_always_gets_a_command_rejected(self, args, bad, position):
        self.assertIsNone(testing._validate_test_command(args), args)
        changed = [*args[:position], bad, *args[position:]]
        self.assertIsNotNone(testing._validate_test_command(changed), changed)


class TestCommandExecution(WorkspaceTestCase):

    @given(st.lists(st.sampled_from([*SAFE_ARGS, "pytest", "python"]), min_size=1, max_size=5),
           st.sampled_from([";", "&&", "||", "`", "$("]), st.text(max_size=10), st.integers(0, 5))
    def test_shell_chaining_never_reaches_the_sandbox(self, words, chain, tail, position):
        command = " ".join(words[:position]) + chain + tail + " " + " ".join(words[position:])
        with mock.patch.object(sandbox, "run", side_effect=AssertionError("sandbox reached")) as run:
            code, output = testing._execute_test_command(command)
        run.assert_not_called()
        self.assertIsNone(code)
        self.assertTrue(output.startswith("Error"), output)

    @given(st.text(max_size=60))
    def test_any_command_text_gives_a_result_not_an_exception(self, command):
        fake = sandbox.SandboxResult(0, "ok", ["test"], 0.0)
        with mock.patch.object(sandbox, "run", return_value=fake):
            code, output = testing._execute_test_command(command)
        self.assertIsInstance(output, str)
        self.assertIn(code, (None, 0))


# --------------------------------------------------------------------------- source code

class TestSourceHandling(unittest.TestCase):

    @given(python_like | script_like)
    def test_masking_keeps_length_and_line_breaks_and_only_blanks(self, code):
        masked = mask_strings_and_comments(code)
        self.assertEqual(len(masked), len(code))
        self.assertEqual([i for i, c in enumerate(masked) if c == "\n"], [i for i, c in enumerate(code) if c == "\n"])
        self.assertFalse([(a, b) for a, b in zip(code, masked) if a != b and b != " "])

    @given(python_like)
    @example("\r\x80")  # CPython 3.12+'s tokenizer raised UnicodeDecodeError here
    def test_detection_never_fails_and_reports_real_lines(self, code):
        findings = LegacySmellDetector.scan_code(code, "module.py")
        last = code.count("\n") + 1
        for f in findings:
            self.assertGreaterEqual(f["line_number"], 1)
            self.assertLessEqual(f["line_number"], last)

    @given(python_like)
    def test_python_rewrites_keep_parseable_code_parseable(self, code):
        new, notes = CodeModernizer.modernize_python(code)
        self.assertIsInstance(new, str)
        self.assertIsInstance(notes, list)
        try:
            ast.parse(code)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return
        ast.parse(new)  # behavior preservation starts here: a rewrite must not break parsing

    @given(script_like)
    @example("var x = 1; var y = x;")
    def test_script_rewrites_only_turn_var_into_let(self, code):
        new, _ = CodeModernizer.modernize_typescript(code, "a.ts")
        self.assertEqual(len(new), len(code))
        changed = {(a, b) for a, b in zip(code, new) if a != b}
        self.assertLessEqual(changed, {("v", "l"), ("a", "e"), ("r", "t")}, (code, new))
        for match in re.finditer("let", new):
            i = match.start()
            if code[i:i + 3] != "let":
                self.assertEqual(code[i:i + 3], "var")

    @given(python_like)
    def test_graph_builder_raises_only_documented_errors(self, code):
        try:
            graph = code_graph.build_graph_from_code(code)
        except (SyntaxError, ValueError):
            return
        self.assertEqual(len(graph["node_type_ids"]), graph["num_nodes"] if "num_nodes" in graph
                         else len(graph["node_type_ids"]))

    @given(python_like)
    def test_indexing_any_file_records_it(self, code):
        with tempfile.TemporaryDirectory() as root:
            index = codebase_context.CodebaseIndex(root)
            record = index._analyze_file("pkg/mod.py", code, "0" * 40)
        self.assertEqual(record["path"], "pkg/mod.py")
        try:
            ast.parse(code)
            parses = True
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            parses = False
        self.assertEqual(record["parse_error"] is None, parses)


# --------------------------------------------------------------------------- configuration files

toml_scalar = (st.text(max_size=15) | st.integers(-5, 5) | st.booleans()
               | st.sampled_from(["HIGH", "block", "warn", r"\bfloat\(", "(", "^(a+)+$", "os.system", "**/*.py"]))
toml_value = toml_scalar | st.lists(st.text(max_size=10) | st.sampled_from(["os.popen", "S", "E501"]), max_size=4)
RULE_KEYS = ["id", "title", "severity", "enforce", "category", "calls", "imports", "paths", "pattern",
             "require_keyword", "replace_call", "replace_import", "add_keyword", "replacement", "guideline", "x"]


def toml_literal(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, list):
        return "[" + ", ".join(toml_literal(v) for v in value) + "]"
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") \
        .encode("unicode_escape").decode("ascii").replace("\\\\", "\\") + '"'


@st.composite
def rule_pack(draw) -> str:
    lines = ["[pack]", f"name = {toml_literal(draw(st.text(max_size=8)))}"]
    for _ in range(draw(st.integers(0, 4))):
        lines.append("[[rule]]")
        for key in draw(st.lists(st.sampled_from(RULE_KEYS), unique=True, max_size=8)):
            lines.append(f"{key} = {toml_literal(draw(toml_value))}")
    if draw(st.booleans()):
        lines += ["[ruff]", f"select = {toml_literal(draw(st.lists(st.sampled_from(['S', 'E', 'UP', 'zz']), max_size=3)))}"]
    return "\n".join(lines) + "\n"


# Legacy standard-library code: imports (aliased or not, one or several per statement), uses
# of the listed APIs through them, guards, and lookalikes that must not change.
_COMPAT_MODULES = ["collections", "base64", "imp", "os", "pipes", "cgi", "logging", "threading", "datetime",
                   "xml.etree.cElementTree", "telnetlib", "ast"]
_COMPAT_ATTRS = ["collections.Mapping", "collections.OrderedDict", "base64.encodestring", "base64.b64encode",
                 "imp.reload", "imp.load_source", "os.errno.EEXIST", "os.path", "pipes.quote", "cgi.escape",
                 "logging.warn", "threading.currentThread", "datetime.datetime.utcnow", "ast.Num"]


@st.composite
def legacy_stdlib_code(draw):
    lines = []
    for _ in range(draw(st.integers(1, 8))):
        kind = draw(st.sampled_from(["import", "import_as", "from", "use", "call", "rebind", "guard"]))
        mod = draw(st.sampled_from(_COMPAT_MODULES))
        attr = draw(st.sampled_from(_COMPAT_ATTRS))
        head = attr.partition(".")[0]
        if kind == "import":
            lines.append(f"import {', '.join(draw(st.lists(st.sampled_from(_COMPAT_MODULES), min_size=1, max_size=3)))}")
        elif kind == "import_as":
            lines.append(f"import {mod} as {draw(st.sampled_from(['m', 'c', 'html', 'importlib']))}")
        elif kind == "from":
            names = draw(st.lists(st.sampled_from([a.rsplit('.', 1)[1] for a in _COMPAT_ATTRS if a.startswith(mod + '.')]
                                                 or ['x']), min_size=1, max_size=3, unique=True))
            lines.append(f"from {mod} import {', '.join(names)}")
        elif kind == "use":
            lines.append(f"x = {attr}")
        elif kind == "call":
            lines.append(f"y = {attr}({draw(st.sampled_from(['', 'a', 'a, True', '*a', 'a, quote=1']))})")
        elif kind == "rebind":
            lines.append(f"{draw(st.sampled_from(['collections', 'html', 'imp', 'm']))} = None")
        else:
            lines.append(f"try:\n    import {mod}\nexcept ImportError:\n    {head} = None")
    code = "\n".join(lines) + "\n"
    if draw(st.booleans()):  # the same code inside a function
        code = "def f(a):\n" + "".join(f"    {line}\n" for line in code.splitlines())
    return code


class TestPythonUpgradeRewrites(unittest.TestCase):

    @given(legacy_stdlib_code())
    @example("import collections as c\nfrom collections import Mapping\nx = c.Mapping\n")
    def test_rewrites_parse_are_stable_and_leave_no_exact_fix_behind(self, code):
        new, notes = python_compat.apply_fixes(code)
        ast.parse(new)
        self.assertEqual(python_compat.apply_fixes(new)[0], new, "a second pass changes more")
        if new == code:
            self.assertEqual(notes, [])
        # Every remaining finding with an exact replacement has a reason it could not be applied:
        # its call shape (cgi.escape with more arguments) or a statement shared with other names.
        for f in python_compat.scan(new, "m.py"):
            if f["fix"] == "safe":
                self.assertIn(f["smell_id"], {"PY-REMOVED-cgi.escape", "PY-DEPRECATED-xml.etree.cElementTree",
                                              "PY-REMOVED-collections.Mapping", "PY-REMOVED-base64.encodestring",
                                              "PY-REMOVED-imp.reload", "PY-REMOVED-os.errno",
                                              "PY-REMOVED-pipes.quote", "PY-DEPRECATED-logging.warn",
                                              "PY-DEPRECATED-threading.currentThread"}, (code, new))

    @given(python_like)
    def test_scanning_any_source_reports_real_lines(self, code):
        last = code.count("\n") + code.count("\r") + 1
        for f in python_compat.scan(code, "m.py"):
            self.assertTrue(1 <= f["line_number"] <= last)


class TestConfigurationFiles(unittest.TestCase):

    def write(self, text: str) -> str:
        fd, path = tempfile.mkstemp(suffix=".toml")
        with os.fdopen(fd, "w", encoding="utf-8", errors="replace") as f:
            f.write(text)
        self.addCleanup(os.remove, path)
        return path

    @given(st.text(max_size=200) | rule_pack())
    def test_tokens_file_errors_are_configuration_errors(self, text):
        path = self.write(text.replace("[pack]", "[[token]]"))
        try:
            entries = auth.load_tokens_file(path)
        except auth.AuthConfigError:
            return
        self.assertTrue(entries)

    @given(st.text(max_size=200) | st.lists(st.tuples(st.sampled_from([*sorted(policy._FIELDS), "nope"]), toml_value),
                                             max_size=5).map(lambda kv: "\n".join(f"{k} = {toml_literal(v)}" for k, v in kv)))
    def test_policy_errors_are_policy_errors(self, text):
        with contextlib.suppress(policy.PolicyError):
            policy._parse(self.write(text))

    @given(rule_pack() | st.text(max_size=200), python_like)
    def test_any_rule_pack_loads_and_scans_without_failing(self, pack, code):
        with tempfile.TemporaryDirectory() as ws:
            os.makedirs(os.path.join(ws, ".novus", "standards"))
            with open(os.path.join(ws, ".novus", "standards", "fuzz.toml"), "w", encoding="utf-8", errors="replace") as f:
                f.write(pack)
            active = standards.Standards(ws)
            for rule in active.rules:
                if rule["pattern"]:
                    self.assertIsNone(standards.regex_safety.redos_risk(rule["pattern"]))
            active.scan(code, "mod.py")
            active.apply_fixes(code, "mod.py")


if __name__ == "__main__":
    unittest.main()
