"""Rule-pack patterns that could backtrack catastrophically are refused (ReDoS)."""
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

from novuspipeline import standards
from novuspipeline.regex_safety import MAX_PATTERN_LINE, redos_risk
from test_server import WorkspaceTestCase  # also applies the test environment settings

UNSAFE = [r"^(a+)+$", r"(a*)*", r"(a|a)+", r"(a|ab)*", r"(\w+\s?)*$", r"(.*a){20}", r"((ab)*)+", r"(x+x+)+y",
          r"(?:\s*,\s*\w+)*", r"(a?a?)+b", r"((a|b)+c?)*"]
SAFE = [r"\bverify\s*=\s*False\b", r"\bshell\s*=\s*True\b", r"\bfloat\(", r"^\s*import\s+\w+", r"(foo|bar)+",
        r"\d{3}-\d{4}", r"(?:ab)+", r"[a-z]+\d*", r"(a++)+", r"(?>a+)+", r"(ab){3}", r"((ab){3})+",
        r"^from\s+[\w.]+", r"\b(?:md5|sha1)\(", r"(a|b|c)*x", r"(\w|_)+$", r"\s+$", r"time\.sleep\(\s*\d+\s*\)"]


class TestRedosRisk(unittest.TestCase):

    def test_known_catastrophic_shapes_are_refused(self):
        for pattern in UNSAFE:
            with self.subTest(pattern=pattern):
                self.assertIsNotNone(redos_risk(pattern))

    def test_ordinary_lint_patterns_are_accepted(self):
        for pattern in SAFE:
            with self.subTest(pattern=pattern):
                self.assertIsNone(redos_risk(pattern))

    def test_built_in_packs_only_use_safe_patterns(self):
        for name, path in standards.builtin_packs().items():
            pack = standards._read_toml(path)
            for rule in pack.get("rule", []):
                if rule.get("pattern"):
                    with self.subTest(pack=name, rule=rule["id"]):
                        self.assertIsNone(redos_risk(rule["pattern"]))

    def test_validation_refuses_the_rule_with_a_reason(self):
        rule, problems = standards.validate_rule({"id": "X-1", "title": "t", "guideline": "g", "pattern": "^(a+)+$"})
        self.assertIsNone(rule)
        self.assertTrue(any("unsafe `pattern`" in p and "possessive" in p for p in problems), problems)


class TestRedosEndToEnd(WorkspaceTestCase):

    def test_a_hostile_project_pack_cannot_freeze_indexing(self):
        # Before the check, 32 characters took minutes and froze every thread (re holds the GIL).
        os.makedirs(os.path.join(self.root, ".novus", "standards"))
        with open(os.path.join(self.root, ".novus", "standards", "evil.toml"), "w", encoding="utf-8") as f:
            f.write('[pack]\nname = "evil"\n[[rule]]\nid = "EVIL-1"\ntitle = "t"\nguideline = "g"\npattern = "^(a+)+$"\n')
        name = "a" * 40
        self.write("victim.py", f"def {name}() -> int:\n    return 1\n\n\n{name}()\n")
        script = textwrap.dedent(f"""
            import os
            os.environ["NOVUS_LEARN_FROM_HISTORY"] = "0"
            from novuspipeline import codebase_context, standards
            index = codebase_context.CodebaseIndex({self.root!r})
            index.refresh()
            print(standards.Standards({self.root!r}).errors)
        """)
        with tempfile.TemporaryDirectory() as data:
            done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60,
                                  env=dict(os.environ, NOVUS_DATA_DIR=data))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("unsafe `pattern`", done.stdout)

    def test_very_long_lines_skip_pattern_rules(self):
        active_dir = os.path.join(self.root, ".novus", "standards")
        os.makedirs(active_dir)
        with open(os.path.join(active_dir, "p.toml"), "w", encoding="utf-8") as f:
            f.write('[pack]\nname = "p"\n[[rule]]\nid = "P-1"\ntitle = "t"\nguideline = "g"\npattern = "float\\\\("\n')
        active = standards.Standards(self.root)
        short = "x = float(1)\n"
        long_line = "y = float(1)" + " " * MAX_PATTERN_LINE + "\n"
        self.assertTrue([f for f in active.scan(short, "a.py") if f["smell_id"] == "P-1"])
        self.assertFalse([f for f in active.scan(long_line, "a.py") if f["smell_id"] == "P-1"])


if __name__ == "__main__":
    unittest.main()
