"""Standard-library APIs removed or deprecated in newer Pythons (python_compat.py)."""

import ast
import contextlib
import importlib
import importlib.util
import io
import sys
import textwrap
import unittest
import warnings

from novuspipeline import interactive, server
from novuspipeline import python_compat as pc
from novuspipeline.modernizer import CodeModernizer
from test_server import WorkspaceTestCase  # also applies the test environment settings

# Absent on some platforms or builds whatever the version (Windows-only, Unix-only, split into
# separate distro packages, or shimmed by setuptools), so their presence is not checked.
PLATFORM_DEPENDENT = {"msilib", "nis", "spwd", "ossaudiodev", "crypt", "tkinter.tix", "lib2to3", "distutils",
                      "pty.master_open", "pty.slave_open",
                      # asyncio's child watchers live in its Unix event loop: absent on Windows.
                      *(f"asyncio.{n}" for n in ("AbstractChildWatcher", "SafeChildWatcher", "FastChildWatcher",
                                                 "ThreadedChildWatcher", "MultiLoopChildWatcher", "PidfdChildWatcher"))}


def _exists(dotted: str) -> bool | None:
    """True/False whether `dotted` exists on this Python; None if its module cannot load here."""
    parts = dotted.split(".")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(len(parts), 0, -1):
            name = ".".join(parts[:i])
            try:
                if importlib.util.find_spec(name) is None:
                    continue
                obj = importlib.import_module(name)
            except (ImportError, ValueError):  # ValueError: typing.io-style pseudo-modules
                continue
            for attr in parts[i:]:
                if not hasattr(obj, attr):
                    return False
                obj = getattr(obj, attr)
            return True
    return False


def ids(code: str) -> list[str]:
    return [f"{f['smell_id']}@{f['line_number']}" for f in pc.scan(textwrap.dedent(code), "m.py")]


def fix(code: str) -> str:
    return pc.apply_fixes(textwrap.dedent(code))[0]


class TestTableMatchesThisPython(unittest.TestCase):
    """The table's versions are facts about CPython; check them on whichever Python runs the tests."""

    def test_removed_apis_are_gone_and_later_ones_still_there(self):
        here = sys.version_info[:2]
        for api in pc.APIS:
            if api.name in PLATFORM_DEPENDENT:
                continue
            with self.subTest(api=api.name):
                exists = _exists(api.name)
                if api.removed and api.removed <= here:
                    self.assertFalse(exists, f"{api.name} is listed as removed in {api.removed}")
                elif exists is not None:
                    self.assertTrue(exists, f"{api.name} is listed as still present on {here}")

    def test_every_rewrite_target_exists(self):
        for api in pc.APIS:
            if api.rewrite:
                module, attr = api.rewrite
                with self.subTest(api=api.name):
                    self.assertTrue(_exists(f"{module}.{attr}" if attr else module))

    def test_entries_are_consistent(self):
        self.assertEqual(len(pc.BY_NAME), len(pc.APIS), "duplicate names")
        for api in pc.APIS:
            with self.subTest(api=api.name):
                self.assertTrue(api.removed or api.deprecated, "neither removed nor deprecated")
                self.assertLessEqual(api.removed or (0, 0), pc.LATEST)
                if api.removed and api.deprecated:
                    self.assertLess(api.deprecated, api.removed)


class TestDetection(unittest.TestCase):
    def test_modules_and_from_imports(self):
        self.assertEqual(ids("""
            import imp
            import asyncore, smtpd
            from distutils.version import LooseVersion
            import telnetlib as tl
        """), ["PY-REMOVED-imp@2", "PY-REMOVED-asyncore@3", "PY-REMOVED-smtpd@3", "PY-REMOVED-distutils@4",
               "PY-REMOVED-telnetlib@5"])

    def test_attributes_through_aliases(self):
        self.assertEqual(ids("""
            import collections as c
            from datetime import datetime
            import ast
            x = c.Mapping
            y = datetime.utcnow()
            z = ast.Num
        """), ["PY-REMOVED-collections.Mapping@5", "PY-DEPRECATED-datetime.datetime.utcnow@6",
               "PY-REMOVED-ast.Num@7"])

    def test_findings_carry_version_and_replacement(self):
        (f,) = pc.scan("import imp\n", "m.py")
        self.assertEqual((f["severity"], f["removed_in"], f["source"], f["fix"]), ("CRITICAL", "3.12", "compat", None))
        self.assertIn("importlib", f["guideline"])
        (d,) = pc.scan("import logging\nlogging.warn('x')\n", "m.py")
        self.assertEqual((d["severity"], d["removed_in"], d["fix"]), ("MEDIUM", "", "safe"))

    def test_compatibility_code_is_not_reported(self):
        self.assertEqual(ids("""
            try:
                from collections.abc import Mapping
            except ImportError:
                from collections import Mapping
            try:
                import imp
            except (ImportError, AttributeError):
                imp = None
            import sys
            if sys.version_info < (3, 4):
                from imp import reload
            if six.PY2:
                import cgi
        """), [])

    def test_lookalikes_are_not_reported(self):
        self.assertEqual(ids("""
            import collections
            collections = {}
            x = collections.Mapping          # the name was rebound: not the module any more
            def f(ast):
                return ast.Num               # a parameter, not the ast module
            class imp: pass
            imp.reload
            import collections.abc
            y = collections.abc.Mapping      # the current location
            s = "import imp"                 # text, not code
        """), [])

    def test_only_python_files_and_valid_syntax(self):
        self.assertEqual(pc.scan("import imp\n", "notes.txt"), [])
        self.assertEqual(pc.scan("print 'python 2'\nimport imp\n", "m.py"), [])  # Ruff reports the syntax


class TestRewrites(unittest.TestCase):
    def test_collections_abcs(self):
        self.assertEqual(
            fix("import collections\nfrom collections import Mapping, OrderedDict\n\n"
                "def f(x):\n    return isinstance(x, collections.MutableMapping)\n"),
            "import collections.abc\nimport collections\nfrom collections.abc import Mapping\n"
            "from collections import OrderedDict\n\ndef f(x):\n    return isinstance(x, collections.abc.MutableMapping)\n")
        self.assertEqual(fix("import collections as c\nx = c.Sequence\n"),
                         "import collections.abc\nimport collections as c\nx = c.abc.Sequence\n")

    def test_removed_module_import_is_dropped_once_unused(self):
        self.assertEqual(fix("import imp\nimport os\n\ndef again(m):\n    return imp.reload(m)\n"),
                         "import importlib\nimport os\n\ndef again(m):\n    return importlib.reload(m)\n")
        # Still used for something without an exact replacement: the import stays.
        self.assertEqual(fix("import imp\nm = imp.load_source('a', 'b')\nimp.reload(m)\n"),
                         "import importlib\nimport imp\nm = imp.load_source('a', 'b')\nimportlib.reload(m)\n")
        self.assertEqual(fix("import pipes\ncmd = 'ls ' + pipes.quote(name)\n"),
                         "import shlex\ncmd = 'ls ' + shlex.quote(name)\n")

    def test_from_imports_keep_the_bound_name(self):
        self.assertEqual(fix("from base64 import encodestring, b64encode\n"),
                         "from base64 import encodebytes as encodestring, b64encode\n")
        self.assertEqual(fix("from imp import reload, load_source\n"),
                         "from importlib import reload\nfrom imp import load_source\n")
        self.assertEqual(fix("from os import errno, path as p\n"), "from os import path as p\nimport errno\n")
        self.assertEqual(fix("from os import errno as e\n"), "import errno as e\n")
        self.assertEqual(fix("def f():\n    from collections import Mapping, Set\n    return Mapping\n"),
                         "def f():\n    from collections.abc import Mapping, Set\n    return Mapping\n")
        self.assertEqual(fix("if True: from collections import Mapping, OrderedDict\n"),
                         "if True: from collections.abc import Mapping; from collections import OrderedDict\n")

    def test_cgi_escape_only_in_its_exactly_equivalent_form(self):
        self.assertEqual(fix("import cgi\nprint(cgi.escape('<a>'))\n"),
                         "import html\nprint(html.escape('<a>', quote=False))\n")
        # With quote=True, html.escape also escapes ' (cgi.escape did not): left for review.
        code = "import cgi\nprint(cgi.escape(s, True))\n"
        self.assertEqual(fix(code), code)
        # `html` means something else here, so html.escape cannot be used.
        code = "import cgi\nhtml = '<p>'\nprint(cgi.escape(html))\n"
        self.assertEqual(fix(code), code)

    def test_deprecated_aliases(self):
        self.assertEqual(fix("import logging, threading\nlogging.warn('x')\nn = threading.activeCount()\n"),
                         "import logging, threading\nlogging.warning('x')\nn = threading.active_count()\n")
        self.assertEqual(fix("import xml.etree.cElementTree as ET\nfrom xml.etree.cElementTree import parse\n"),
                         "import xml.etree.ElementTree as ET\nfrom xml.etree.ElementTree import parse\n")

    def test_left_alone(self):
        for code in (
            "import xml.etree.cElementTree\n",                       # rewriting needs every use renamed
            "from collections import (Mapping,  # comment\n    Set)\n",  # a comment inside the statement
            "from datetime import datetime\nx = datetime.utcnow()\n",  # aware vs naive: not equivalent
            "try:\n    import imp\nexcept ImportError:\n    imp = None\n",
        ):
            with self.subTest(code=code):
                self.assertEqual(pc.apply_fixes(code), (code, []))

    def test_rewrites_run_and_match_the_old_behavior(self):
        """The rewritten code runs on this Python and gives what the removed API gave."""
        code = fix("""
            import base64, collections, logging, os, threading
            import cgi
            import pipes
            from collections import Mapping
            out = [
                base64.encodestring(b"novus"),
                cgi.escape('<a href="x">&'),
                isinstance({}, collections.MutableMapping) and issubclass(dict, Mapping),
                os.errno.ENOENT,
                pipes.quote("it's"),
                threading.currentThread().name,
                logging.warn is not None,
            ]
        """)
        namespace: dict = {}
        with contextlib.redirect_stderr(io.StringIO()):
            exec(compile(code, "m.py", "exec"), namespace)
        # The values cgi.escape, encodestring, os.errno and pipes.quote returned before their removal.
        self.assertEqual(namespace["out"], [b"bm92dXM=\n", '&lt;a href="x"&gt;&amp;', True, 2,
                                            "'it'\"'\"'s'", "MainThread", True])
        self.assertEqual(pc.scan(code, "m.py"), [])

    def test_every_exact_rewrite_parses_and_is_stable(self):
        for api in pc.APIS:
            if not api.rewrite or api.module or api.single_arg_call:
                continue
            module, attr = api.name.rsplit(".", 1)
            for code in (f"import {module}\nx = {api.name}(y)\n", f"from {module} import {attr}\nx = {attr}(y)\n"):
                with self.subTest(code=code):
                    new, notes = pc.apply_fixes(code)
                    self.assertIsNotNone(ast.parse(new))
                    self.assertEqual(pc.apply_fixes(new), (new, []), "a second pass changes more")
                    self.assertNotIn(api.name, {f["smell_id"].split("-", 2)[2] for f in pc.scan(new, "m.py")})
                    self.assertTrue(notes)


class TestPipeline(unittest.TestCase):
    def test_modernizer_applies_fixes_and_lists_the_rest(self):
        new, notes = CodeModernizer.modernize_python(
            "import collections\nimport telnetlib\n\n\ndef f(x):\n    return isinstance(x, collections.Mapping)\n")
        self.assertIn("collections.abc.Mapping", new)
        self.assertTrue(any("`collections.Mapping` -> `collections.abc.Mapping`" in n for n in notes))
        self.assertTrue(any(n.startswith("Manual review") and "`telnetlib`" in n for n in notes))

    def test_llm_gate_refuses_removed_apis(self):
        from novuspipeline import local_llm
        verdict = local_llm.validate_proposal("import os\n", "import os\nimport imp\n")
        self.assertFalse(verdict["valid"])
        self.assertTrue(any("PY-REMOVED-imp" in i for i in verdict["issues"]))


class TestFixProject(WorkspaceTestCase):
    """`novuspipeline fix` commits these rewrites like any other, after the project's tests pass."""

    def test_project_fix_rewrites_removed_apis_on_a_branch(self):
        legacy = ("import collections\nimport imp\n\n\ndef is_map(x):\n    return isinstance(x, collections.Mapping)\n\n\n"
                  "def again(m):\n    return imp.reload(m)\n")
        self.write("app/__init__.py", "")
        self.write("app/legacy.py", legacy)
        self.write("test_app.py", "import unittest\nfrom app import legacy\n\nclass T(unittest.TestCase):\n"
                                  "    def test_api(self):\n        self.assertTrue(callable(legacy.is_map))\n")
        self.commit_all()
        if sys.version_info >= (3, 12):  # `import imp` itself fails here: the test cannot run before the fix
            self.write("app/legacy.py", legacy.replace("import imp\n", "").replace("imp.reload", "__import__('importlib').reload"))
            self.commit_all()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = interactive.run(server, self.root, assume_yes=True, branch="novus/upgrade")
        self.assertEqual(code, 0, out.getvalue())
        fixed = self.repo.git.show("novus/upgrade:app/legacy.py")
        self.assertIn("collections.abc.Mapping", fixed)
        self.assertNotIn("import imp\n", fixed)
        self.assertEqual(pc.scan(fixed, "app/legacy.py"), [])


if __name__ == "__main__":
    unittest.main()
