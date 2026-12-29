import json

import pytest

from gs_agents import Agent, ScriptedModel, Trace, default_registry
from gs_agents.memory import ShortTermMemory
from gs_agents.models import ModelError, OpenAICompatibleModel, load_dotenv
from gs_agents.planner import FinalAnswer, ParseError, ToolCall, parse_plan, parse_step


@pytest.fixture
def tools(tmp_path):
    (tmp_path / "notes.md").write_text(
        "# Lithography\n\n## Yellow light\n\nPhotoresist reacts to ultraviolet light, so bays use yellow light.\n",
        encoding="utf-8",
    )
    return default_registry(tmp_path)


def reply(**data):
    return json.dumps(data)


PLAN = reply(plan=["Compute 3 * 25.", "Search the notes.", "Answer."])
CALC = reply(thought="compute", action={"tool": "calculator", "args": {"expression": "3 * 25"}})
SEARCH = reply(thought="look up", action={"tool": "search_notes", "args": {"query": "yellow light"}})
ANSWER = reply(thought="done", answer="75 wafers; yellow light protects the photoresist.")


def run(tools, replies, max_steps=6):
    model = ScriptedModel(replies)
    trace = Trace(console=False)
    agent = Agent(model, tools, max_steps=max_steps, trace=trace)
    return agent, model, agent.run("How many wafers in 3 lots of 25, and why yellow light?")


def test_loop_plans_acts_observes_and_answers(tools):
    agent, model, result = run(tools, [PLAN, CALC, SEARCH, ANSWER])
    assert result.status == "answered"
    assert result.answer.startswith("75 wafers")
    assert result.plan == ["Compute 3 * 25.", "Search the notes.", "Answer."]
    assert [s.action for s in agent.memory.steps] == [
        "calculator(expression='3 * 25')",
        "search_notes(query='yellow light')",
    ]
    assert agent.memory.steps[0].observation == "75"
    assert "yellow light" in agent.memory.steps[1].observation.lower()
    kinds = [e["kind"] for e in result.trace]
    assert kinds == ["goal", "plan", "thought", "action", "observation", "thought", "action", "observation", "thought", "answer"]


def test_memory_is_sent_back_to_the_model(tools):
    _, model, _ = run(tools, [PLAN, CALC, SEARCH, ANSWER])
    last_prompt = model.calls[-1][1]["content"]
    assert "Plan:" in last_prompt
    assert "calculator(expression='3 * 25')" in last_prompt
    assert "observation: 75" in last_prompt


def test_tool_errors_become_observations(tools):
    bad = reply(thought="try", action={"tool": "calculator", "args": {"expression": "__import__('os')"}})
    unknown = reply(thought="try", action={"tool": "delete_files", "args": {}})
    agent, _, result = run(tools, [PLAN, bad, unknown, CALC, ANSWER])
    assert result.status == "answered"
    assert agent.memory.steps[0].observation.startswith("Error: calculator failed")
    assert agent.memory.steps[1].observation.startswith("Error: unknown tool")


def test_max_steps_stops_the_loop(tools):
    agent, _, result = run(tools, [PLAN, CALC, CALC, CALC], max_steps=3)
    assert result.status == "max_steps"
    assert result.answer is None
    assert result.steps == 3
    assert result.trace[-1]["kind"] == "stop"


def test_invalid_reply_gets_one_retry(tools):
    agent, model, result = run(tools, [PLAN, "I think the answer is 75.", ANSWER])
    assert result.status == "answered"
    assert "not valid JSON" in model.calls[-1][1]["content"]


def test_two_invalid_replies_stop_the_run(tools):
    _, _, result = run(tools, [PLAN, "nope", "still nope"])
    assert result.status == "parse_error"
    assert result.answer is None


def test_unparsable_plan_does_not_stop_the_run(tools):
    agent, _, result = run(tools, ["no plan here", CALC, ANSWER])
    assert result.status == "answered"
    assert result.plan == []


def test_exhausted_scripted_model_is_reported(tools):
    _, _, result = run(tools, [PLAN, CALC])
    assert result.status == "model_error"


def test_scripted_model_is_deterministic(tools):
    first = run(tools, [PLAN, CALC, SEARCH, ANSWER])[2]
    second = run(tools, [PLAN, CALC, SEARCH, ANSWER])[2]
    assert first.trace == second.trace


def test_parser_accepts_fenced_json_and_rejects_garbage():
    fence = "```"
    assert parse_plan(fence + 'json\n{"plan": ["a", "b"]}\n' + fence) == ["a", "b"]
    step = parse_step('Sure: {"thought": "t", "action": {"tool": "calculator", "args": {"expression": "1+1"}}}')
    assert isinstance(step, ToolCall) and step.tool == "calculator"
    assert isinstance(parse_step('{"answer": "ok"}'), FinalAnswer)
    with pytest.raises(ParseError):
        parse_step("no json")
    with pytest.raises(ParseError):
        parse_plan('{"plan": []}')


def test_memory_render_and_reset():
    memory = ShortTermMemory()
    memory.reset("goal")
    memory.set_plan(["one"])
    memory.add_step("think", "calculator(expression='1')", "1")
    text = memory.render()
    assert "Goal: goal" in text and "1. one" in text and "observation: 1" in text
    memory.reset("new")
    assert memory.steps == [] and memory.plan == []


def test_dotenv_loader_does_not_override_environment(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# comment\nGS_AGENTS_MODEL="from-file"\nexport GS_AGENTS_BASE_URL=http://localhost:11434/v1\n', encoding="utf-8")
    monkeypatch.delenv("GS_AGENTS_MODEL", raising=False)
    monkeypatch.setenv("GS_AGENTS_BASE_URL", "http://already-set/v1")
    loaded = load_dotenv(env)
    assert loaded == {"GS_AGENTS_MODEL": "from-file"}
    import os

    assert os.environ["GS_AGENTS_BASE_URL"] == "http://already-set/v1"


def test_live_client_requires_key_and_model(monkeypatch, tmp_path):
    for key in ("GS_AGENTS_API_KEY", "GS_AGENTS_MODEL"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(ModelError, match="API key"):
        OpenAICompatibleModel.from_env(tmp_path / "missing.env")
    with pytest.raises(ModelError, match="model name"):
        OpenAICompatibleModel(api_key="placeholder", model="")
