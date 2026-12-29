import io
import json
import subprocess
import sys
from pathlib import Path

from gs_agents.trace import Trace

ROOT = Path(__file__).resolve().parents[1]


def test_trace_writes_console_and_jsonl(tmp_path):
    stream = io.StringIO()
    path = tmp_path / "run.jsonl"
    trace = Trace(console=True, jsonl_path=path, stream=stream)
    trace.record("goal", goal="Add numbers", model="scripted")
    trace.record("plan", steps=["compute", "answer"])
    trace.record("thought", step=1, text="use the calculator")
    trace.record("action", step=1, tool="calculator", args={"expression": "2 + 2"})
    trace.record("observation", step=1, text="4")
    trace.record("answer", text="4", step=2)

    console = stream.getvalue()
    assert "Goal: Add numbers" in console
    assert "  1. compute" in console
    assert '[step 1] Action: calculator(expression="2 + 2")' in console
    assert "[step 1] Observation: 4" in console
    assert "Answer: 4" in console

    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [e["kind"] for e in lines] == ["goal", "plan", "thought", "action", "observation", "answer"]
    assert lines[3]["args"] == {"expression": "2 + 2"}
    assert lines == trace.events


def test_trace_jsonl_is_truncated_on_new_run(tmp_path):
    path = tmp_path / "run.jsonl"
    Trace(console=False, jsonl_path=path).record("goal", goal="a", model="m")
    Trace(console=False, jsonl_path=path).record("goal", goal="b", model="m")
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1


def test_example_runs_offline_and_prints_trace(tmp_path):
    trace_path = tmp_path / "example.jsonl"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "basic_task.py"), "--trace", str(trace_path)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin", "GS_AGENTS_API_KEY": ""},
    )
    assert proc.returncode == 0, proc.stderr
    assert "Model: scripted" in proc.stdout
    assert "Action: calculator" in proc.stdout
    assert "Action: search_notes" in proc.stdout
    assert "Answer: 3 lots hold 75 wafers." in proc.stdout
    events = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    assert events[-1]["kind"] == "answer"
