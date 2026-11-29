"""
Codebase-index performance on generated repositories of increasing size.

For each size, a deterministic synthetic repository is generated (packages of modules that
import each other, functions with and without legacy smells, classes, tests), committed to
git, and measured in a fresh process:

  cold_s        first full index (parse, rule engine, Ruff, GNN when installed)
  warm_s        refresh with nothing changed (hashing only)
  one_change_s  refresh after one file changed
  analysis_s    codebase-level analysis over the index (cycles, dead code, clones, hotspots)
  peak_rss_mb   peak resident memory of the measuring process
  index_mb      size of .novus_index/ on disk
  edges         resolved import-graph edges

Usage:
  python benchmarks/index_benchmark.py                       # sizes 250 and 2000, print JSON
  python benchmarks/index_benchmark.py --sizes 250 --check benchmarks/budgets.json

--check fails (exit 1) when a measurement exceeds its budget. Budgets are deliberately
loose (several times what a CI runner measures) so they catch regressions in complexity,
not noise; tighten them when the code gets faster.
"""

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile

SMELLS = [
    "    try:\n        return {arg}[0]\n    except:\n        return None\n",
    "    import os\n    return os.popen(str({arg})).read()\n",
    "    return eval(str({arg}))\n",
]
CLEAN = [
    "    total = 0\n    for item in {arg}:\n        total += len(str(item))\n    return total\n",
    "    result = [x for x in {arg} if x]\n    return sorted(result, key=str)\n",
    "    if not {arg}:\n        raise ValueError(\"empty\")\n    return {arg}\n",
    "    data = dict(enumerate({arg}))\n    return {{k: v for k, v in data.items() if v}}\n",
]


def generate(root: str, files: int, seed: int = 7) -> dict:
    """A repository with `files` modules in packages of 25, plus one test per 5 modules."""
    rng = random.Random(seed)
    modules = []
    for i in range(files):
        pkg = f"pkg{i // 25:03d}"
        modules.append((pkg, f"mod{i % 25:02d}"))
    lines = 0
    for i, (pkg, mod) in enumerate(modules):
        os.makedirs(os.path.join(root, "src", pkg), exist_ok=True)
        init = os.path.join(root, "src", pkg, "__init__.py")
        if not os.path.exists(init):
            open(init, "w").close()
        # Imports point at earlier modules: mostly the same package, some across packages.
        imports = set()
        for _ in range(rng.randint(0, 4)):
            if i == 0:
                break
            j = rng.randrange(max(0, i - 30), i) if rng.random() < 0.7 else rng.randrange(0, i)
            imports.add(modules[j])
        out = [f'"""Generated module {pkg}.{mod}."""\n']
        out += [f"from src.{p} import {m}\n" for p, m in sorted(imports)]
        out.append("\n")
        for f in range(rng.randint(5, 12)):
            arg = rng.choice(["items", "values", "data"])
            typed = rng.random() < 0.6
            sig = f"def func_{f}({arg}: list) -> object:\n" if typed else f"def func_{f}({arg}):\n"
            body = rng.choice(SMELLS) if rng.random() < 0.12 else rng.choice(CLEAN)
            out.append(sig + f'    """Function {f}."""\n' + body.format(arg=arg) + "\n\n")
        if rng.random() < 0.4:
            out.append("class Service:\n    def __init__(self, name: str) -> None:\n        self.name = name\n\n"
                       "    def describe(self) -> str:\n        return f\"service {self.name}\"\n\n\n")
        for p, m in sorted(imports):
            out.append(f"def uses_{p}_{m}() -> object:\n    return {m}.func_0([1, 2, 3])\n\n\n")
        text = "".join(out)
        lines += text.count("\n")
        with open(os.path.join(root, "src", pkg, f"{mod}.py"), "w", encoding="utf-8") as fh:
            fh.write(text)
    os.makedirs(os.path.join(root, "tests"), exist_ok=True)
    for i, (pkg, mod) in enumerate(modules[::5]):
        with open(os.path.join(root, "tests", f"test_{pkg}_{mod}_{i}.py"), "w", encoding="utf-8") as fh:
            fh.write(f"from src.{pkg} import {mod}\n\n\ndef test_func_0() -> None:\n"
                     f"    assert {mod}.func_0([1]) is not None\n")
    env = dict(os.environ, GIT_AUTHOR_NAME="bench", GIT_AUTHOR_EMAIL="bench@localhost",
               GIT_COMMITTER_NAME="bench", GIT_COMMITTER_EMAIL="bench@localhost")
    for cmd in (["git", "init", "-q"], ["git", "add", "-A"], ["git", "commit", "-q", "-m", "generated"]):
        subprocess.run(cmd, cwd=root, check=True, env=env, stdout=subprocess.DEVNULL)
    return {"files": files, "lines": lines}


MEASURE = r"""
import json, os, resource, sys, time
os.environ["NOVUS_LEARN_FROM_HISTORY"] = "0"   # measured separately: this is the index
from novuspipeline import codebase_context
root = sys.argv[1]
index = codebase_context.CodebaseIndex(root)
t = time.perf_counter(); stats = index.refresh(); cold = time.perf_counter() - t
t = time.perf_counter(); index.refresh(); warm = time.perf_counter() - t
target = os.path.join(root, "src", "pkg000", "mod01.py")
with open(target, "a", encoding="utf-8") as f:
    f.write("\n\ndef added_later(x: int) -> int:\n    return x + 1\n")
t = time.perf_counter(); index.refresh(); one = time.perf_counter() - t
t = time.perf_counter(); index.context_smells(); index.hotspots(10); analysis = time.perf_counter() - t
edges = sum(len(v) for v in index._forward().values())
size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(os.path.join(root, ".novus_index")) for f in fs)
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
rss_mb = rss / 1024 if sys.platform != "darwin" else rss / 1024 / 1024
print(json.dumps({"functions": stats["functions"], "gnn": stats["gnn"], "edges": edges,
                  "cold_s": round(cold, 2), "warm_s": round(warm, 3), "one_change_s": round(one, 3),
                  "analysis_s": round(analysis, 2), "peak_rss_mb": round(rss_mb), "index_mb": round(size / 2**20, 1)}))
"""


def measure(files: int) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"novus-bench-{files}-") as root:
        result = generate(root, files)
        env = dict(os.environ, NOVUS_DATA_DIR=os.path.join(root, ".data"))
        done = subprocess.run([sys.executable, "-c", MEASURE, root], capture_output=True, text=True, env=env)
        if done.returncode != 0:
            raise SystemExit(f"measurement failed for {files} files:\n{done.stderr}")
        result.update(json.loads(done.stdout.strip().splitlines()[-1]))
        return result


def check(results: list[dict], budgets: dict) -> list[str]:
    problems = []
    for r in results:
        budget = budgets.get(str(r["files"]))
        if not budget:
            problems.append(f"no budget for {r['files']} files")
            continue
        for key, limit in budget.items():
            if r[key] > limit:
                problems.append(f"{r['files']} files: {key} = {r[key]} exceeds the budget of {limit}")
    return problems


def markdown(results: list[dict], budgets: dict) -> str:
    keys = ["lines", "functions", "edges", "cold_s", "warm_s", "one_change_s", "analysis_s", "peak_rss_mb", "index_mb"]
    rows = ["| files | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for r in results:
        b = budgets.get(str(r["files"]), {})
        cells = [f"{r[k]}" + (f" (≤ {b[k]})" if k in b else "") for k in keys]
        rows.append(f"| {r['files']} | " + " | ".join(cells) + " |")
    return "\n".join(rows) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", default="250,2000", help="comma-separated file counts")
    parser.add_argument("--check", metavar="BUDGETS", help="JSON budgets per size; exit 1 when one is exceeded")
    args = parser.parse_args()
    results = [measure(int(n)) for n in args.sizes.split(",")]
    budgets = {}
    if args.check:
        with open(args.check, encoding="utf-8") as f:
            budgets = json.load(f)
    print(json.dumps(results, indent=1))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write("### Codebase index performance\n\n" + markdown(results, budgets))
    problems = check(results, budgets) if args.check else []
    for p in problems:
        print(f"BUDGET EXCEEDED: {p}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
