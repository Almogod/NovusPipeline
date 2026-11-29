"""
Static rejection of regular expressions that can backtrack catastrophically (ReDoS).

Rule packs carry `pattern` regexes, and project packs come from the workspace, which is
untrusted content. Python's `re` cannot be interrupted and holds the interpreter lock while
it backtracks, so one pattern such as `^(a+)+$` and one matching line of code would freeze
the whole server, HTTP probes included. Patterns are therefore checked when a rule is
validated, and two shapes are refused:

  nested quantifiers           (a+)+   (\\w+\\s?)*   (.*,){10}
  repeated, overlapping        (a|ab)+  (\\w|_)*
  alternatives

The check is conservative: it may refuse a pattern that would in fact be fast, and then
says how to rewrite it. Possessive quantifiers (`a++`) and atomic groups (`(?>...)`) never
backtrack, so they are allowed. Lines longer than MAX_PATTERN_LINE are not matched against
patterns at all, which bounds the remaining polynomial cases (`\\s+$` on a huge line).
"""
from __future__ import annotations

import re
from typing import Any

try:  # Python 3.11+
    from re import _constants as _c  # type: ignore[attr-defined]
    from re import _parser as _p  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - older interpreters are not supported
    _p = _c = None

MAX_PATTERN_LINE = 4000

_ANY = object()  # "may start with any character"
_RANGE_LIMIT = 256

_HINT = ("rewrite it without repeating a group that itself contains a quantifier or overlapping "
         "alternatives, or make the inner repetition possessive (`a++`) or atomic (`(?>...)`)")


def redos_risk(pattern: str) -> str | None:
    """Why `pattern` could backtrack catastrophically, or None. Invalid patterns return None
    (re.compile reports those)."""
    if _p is None:
        return None
    try:
        parsed = _p.parse(pattern)
    except (re.error, RecursionError, OverflowError):
        return None
    try:
        return _walk(list(parsed), inside_repeat=False)
    except RecursionError:
        return "the pattern is too deeply nested to check"


def _repeating(hi: Any) -> bool:
    return hi is _c.MAXREPEAT or hi > 1


def _walk(items: list, inside_repeat: bool) -> str | None:
    for op, av in items:
        if op in (_c.MAX_REPEAT, _c.MIN_REPEAT):
            lo, hi, sub = av
            if inside_repeat and lo != hi:  # a variable-length repetition inside a repeated group
                return f"nested quantifiers can backtrack exponentially; {_HINT}"
            if _repeating(hi):
                problem = _branch_overlap(list(sub)) or _walk(list(sub), inside_repeat=True)
            else:
                problem = _walk(list(sub), inside_repeat)
        elif op == getattr(_c, "POSSESSIVE_REPEAT", None):
            problem = _walk(list(av[2]), inside_repeat=False)  # never backtracks into
        elif op == getattr(_c, "ATOMIC_GROUP", None):
            problem = _walk(list(av), inside_repeat=False)
        elif op == _c.SUBPATTERN:
            problem = _walk(list(av[3]), inside_repeat)
        elif op == _c.BRANCH:
            problem = None
            for branch in av[1]:
                problem = problem or _walk(list(branch), inside_repeat)
        elif op in (_c.ASSERT, _c.ASSERT_NOT):
            problem = _walk(list(av[1]), inside_repeat)
        elif op == _c.GROUPREF_EXISTS:
            problem = _walk(list(av[1]), inside_repeat) or (_walk(list(av[2]), inside_repeat) if av[2] else None)
        else:
            problem = None
        if problem:
            return problem
    return None


def _branch_overlap(items: list) -> str | None:
    """A repeated group whose alternatives can start with the same character."""
    for op, av in items:
        if op == _c.SUBPATTERN:
            found = _branch_overlap(list(av[3]))
            if found:
                return found
        elif op == _c.BRANCH:
            firsts = [_first(list(b)) for b in av[1]]
            for i in range(len(firsts)):
                for j in range(i + 1, len(firsts)):
                    a, b = firsts[i], firsts[j]
                    if a is _ANY or b is _ANY or (a & b):
                        return f"repeated alternatives that can match the same text backtrack exponentially; {_HINT}"
    return None


def _first(items: list) -> Any:
    """The characters a sequence can start with: a set of code points, or _ANY."""
    for op, av in items:
        if op == _c.AT:
            continue  # anchors consume nothing
        if op == _c.LITERAL:
            return {av}
        if op == _c.IN:
            chars: set[int] = set()
            for kind, value in av:
                if kind == _c.LITERAL:
                    chars.add(value)
                elif kind == _c.RANGE and value[1] - value[0] < _RANGE_LIMIT:
                    chars.update(range(value[0], value[1] + 1))
                else:  # negation, categories (\w, \d, ...), large ranges
                    return _ANY
            return chars
        if op == _c.SUBPATTERN:
            return _first(list(av[3]))
        if op in (_c.MAX_REPEAT, _c.MIN_REPEAT) and av[0] >= 1:
            return _first(list(av[2]))
        return _ANY  # optional elements, ANY, categories, groups, lookarounds: be conservative
    return _ANY  # an empty alternative matches the empty string
