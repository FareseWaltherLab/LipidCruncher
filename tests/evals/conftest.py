"""Token use of an eval run, to know what a run costs, and each case's
pass rate when the run repeats cases (EVAL_REPEATS).

Every AI call goes through ``AIClientService.create_client``; the eval
module wraps the client it returns (fixture ``_record_usage``), adds up the
``usage`` the API reports on each response, and the totals are printed at
the end of the run. Counts are per process: run the eval suite without
``-n`` to see them all.
"""
from collections import Counter

import pytest

from app.services.ai_chat.ai_client import AIClientService

USAGE: Counter = Counter()

_FIELDS = (
    "input_tokens", "output_tokens",
    "cache_creation_input_tokens", "cache_read_input_tokens",
)


def _record(message) -> None:
    usage = getattr(message, "usage", None)
    if usage is None:
        return
    USAGE["calls"] += 1
    for field in _FIELDS:
        USAGE[field] += getattr(usage, field, 0) or 0


class _Stream:
    """A message stream whose final message is counted."""

    def __init__(self, stream):
        self._stream = stream

    def __getattr__(self, name):
        return getattr(self._stream, name)

    def get_final_message(self):
        message = self._stream.get_final_message()
        _record(message)
        return message


class _StreamManager:
    def __init__(self, manager):
        self._manager = manager

    def __enter__(self):
        return _Stream(self._manager.__enter__())

    def __exit__(self, *exc):
        return self._manager.__exit__(*exc)


class _Messages:
    def __init__(self, messages):
        self._messages = messages

    def create(self, **kwargs):
        message = self._messages.create(**kwargs)
        _record(message)
        return message

    def stream(self, **kwargs):
        return _StreamManager(self._messages.stream(**kwargs))


class _Client:
    def __init__(self, client):
        self._client = client
        self.messages = _Messages(client.messages)

    def __getattr__(self, name):
        return getattr(self._client, name)


@pytest.fixture(scope="module")
def _record_usage():
    real = AIClientService.create_client
    AIClientService.create_client = staticmethod(lambda: _Client(real()))
    try:
        yield
    finally:
        AIClientService.create_client = staticmethod(real)


# Case id -> [passed, run] of test_eval_case.
RATES: dict = {}


def pytest_runtest_logreport(report):
    if report.when != "call" or "test_eval_case[" not in report.nodeid:
        return
    case = report.nodeid.split("[", 1)[1].rsplit("-run", 1)[0]
    counts = RATES.setdefault(case, [0, 0])
    counts[0] += report.passed
    counts[1] += 1


def pytest_terminal_summary(terminalreporter):
    if any(n > 1 for _, n in RATES.values()):
        terminalreporter.write_sep("-", "pass rates (cases below 100%)")
        for case, (passed, n) in sorted(RATES.items()):
            if passed < n:
                terminalreporter.write_line(f"{case}: {passed}/{n}")
        total = sum(p for p, _ in RATES.values()), sum(n for _, n in RATES.values())
        terminalreporter.write_line(f"all cases: {total[0]}/{total[1]}")
    if not USAGE["calls"]:
        return
    terminalreporter.write_sep("-", "AI token use")
    for key in ("calls",) + _FIELDS:
        terminalreporter.write_line(f"{key}: {USAGE[key]:,}")
