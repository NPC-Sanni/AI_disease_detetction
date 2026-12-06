import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from alerts.notifier import default_notifier


@pytest.fixture(autouse=True)
def _isolate_alert_notifier(tmp_path, monkeypatch):
    monkeypatch.setattr(default_notifier, "log_path", tmp_path / "alerts_log.jsonl")
    default_notifier.reset_dedupe()
