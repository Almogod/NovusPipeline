"""
Prometheus metrics for a shared (HTTP) server, without a client library.

Served at `GET /metrics` in the Prometheus text exposition format (0.0.4) when
NOVUS_METRICS_TOKEN is set; scrapers send `Authorization: Bearer <that token>`. The token
only grants /metrics, never tools, so a monitoring system needs no MCP role.

Metrics are per process (the container runs one). Label values come from fixed sets (tool
names, outcomes), so cardinality is bounded. Nothing here records arguments, paths or
callers; those belong in the audit log.
"""
from __future__ import annotations

import hmac
import math
import os
import threading
import time

ENV_METRICS_TOKEN = "NOVUS_METRICS_TOKEN"
CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

# Tool calls range from milliseconds (reads) to the pipeline's hour-long timeout.
TOOL_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600, 1800, 3600)
SANDBOX_BUCKETS = (0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600)

_LOCK = threading.Lock()
_START = time.time()


class _Counter:
    def __init__(self, name: str, help_text: str, labels: tuple[str, ...]) -> None:
        self.name, self.help, self.labels = name, help_text, labels
        self.values: dict[tuple[str, ...], float] = {}

    def inc(self, *label_values: str, amount: float = 1.0) -> None:
        with _LOCK:
            self.values[label_values] = self.values.get(label_values, 0.0) + amount

    def render(self) -> list[str]:
        lines = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} counter"]
        for values, count in sorted(self.values.items()):
            lines.append(f"{self.name}{_labels(self.labels, values)} {_num(count)}")
        return lines


class _Histogram:
    def __init__(self, name: str, help_text: str, labels: tuple[str, ...], buckets: tuple[float, ...]) -> None:
        self.name, self.help, self.labels, self.buckets = name, help_text, labels, buckets
        self.series: dict[tuple[str, ...], list[float]] = {}  # bucket counts..., sum, count

    def observe(self, seconds: float, *label_values: str) -> None:
        with _LOCK:
            row = self.series.setdefault(label_values, [0.0] * (len(self.buckets) + 2))
            for i, bound in enumerate(self.buckets):
                if seconds <= bound:
                    row[i] += 1
            row[-2] += seconds
            row[-1] += 1

    def render(self) -> list[str]:
        lines = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} histogram"]
        bucket_names = (*self.labels, "le")
        for values, row in sorted(self.series.items()):
            for i, bound in enumerate(self.buckets):
                le = _labels(bucket_names, (*values, _num(bound)))
                lines.append(f"{self.name}_bucket{le} {_num(row[i])}")
            lines.append(f"{self.name}_bucket{_labels(bucket_names, (*values, '+Inf'))} {_num(row[-1])}")
            lines.append(f"{self.name}_sum{_labels(self.labels, values)} {_num(row[-2])}")
            lines.append(f"{self.name}_count{_labels(self.labels, values)} {_num(row[-1])}")
        return lines


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _labels(names: tuple[str, ...], values: tuple[str, ...]) -> str:
    if not names:
        return ""
    return "{" + ",".join(f'{n}="{_escape(v)}"' for n, v in zip(names, values)) + "}"


def _num(value: float) -> str:
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    return repr(float(value)) if value != int(value) else str(int(value))


TOOL_CALLS = _Counter("novus_tool_calls_total",
                      "Tool calls by tool, annotation kind and outcome (ok, error, denied, forbidden).",
                      ("tool", "kind", "outcome"))
TOOL_SECONDS = _Histogram("novus_tool_duration_seconds", "Duration of tool calls that ran.", ("tool", "kind"),
                          TOOL_BUCKETS)
SANDBOX_RUNS = _Counter("novus_sandbox_runs_total",
                        "Test commands run in the sandbox by outcome (passed, failed, timeout, refused, error).",
                        ("outcome",))
SANDBOX_SECONDS = _Histogram("novus_sandbox_duration_seconds", "Duration of sandboxed test runs.", (),
                             SANDBOX_BUCKETS)
TOKEN_RELOADS = _Counter("novus_auth_token_file_reloads_total",
                         "Reloads of NOVUS_AUTH_TOKENS_FILE after it changed, by result (ok, error).", ("result",))
_ALL = (TOOL_CALLS, TOOL_SECONDS, SANDBOX_RUNS, SANDBOX_SECONDS, TOKEN_RELOADS)


def tool_call(tool: str, kind: str, outcome: str, seconds: float | None = None) -> None:
    TOOL_CALLS.inc(tool, kind, outcome)
    if seconds is not None:
        TOOL_SECONDS.observe(seconds, tool, kind)


def sandbox_run(outcome: str, seconds: float | None = None) -> None:
    SANDBOX_RUNS.inc(outcome)
    if seconds is not None:
        SANDBOX_SECONDS.observe(seconds)


def render(gauges: dict[str, tuple[str, float]] | None = None) -> str:
    """The exposition text. `gauges` adds point-in-time values: {name: (help, value)}."""
    from . import __version__
    lines = ["# HELP novus_build_info NovusPipeline version.", "# TYPE novus_build_info gauge",
             f'novus_build_info{{version="{_escape(__version__)}"}} 1',
             "# HELP novus_process_start_time_seconds Start time of the process (Unix time).",
             "# TYPE novus_process_start_time_seconds gauge", f"novus_process_start_time_seconds {_num(_START)}"]
    for name, (help_text, value) in sorted((gauges or {}).items()):
        lines += [f"# HELP {name} {help_text}", f"# TYPE {name} gauge", f"{name} {_num(value)}"]
    with _LOCK:
        for metric in _ALL:
            lines += metric.render()
    return "\n".join(lines) + "\n"


def configured_token() -> str:
    return os.environ.get(ENV_METRICS_TOKEN, "")


def check_token_config() -> str | None:
    """A problem with NOVUS_METRICS_TOKEN, or None."""
    token = configured_token()
    if token and len(token) < 24:
        return (f"{ENV_METRICS_TOKEN} must be at least 24 characters; generate one with "
                "`novuspipeline token create`")
    return None


def authorized(header: str | None) -> bool:
    """Whether an Authorization header carries the metrics token (constant-time)."""
    token = configured_token()
    if not token or not header or not header.startswith("Bearer "):
        return False
    return hmac.compare_digest(header[len("Bearer "):].strip().encode(), token.encode())


def reset() -> None:
    """Clears every series (tests)."""
    with _LOCK:
        for metric in _ALL:
            if isinstance(metric, _Counter):
                metric.values.clear()
            else:
                metric.series.clear()
