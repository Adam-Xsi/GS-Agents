# GS-Agents

An agent built around an existing language model that plans steps and uses tools, with a readable step-by-step trace.

The agent takes a goal, asks the model for a short plan, then repeats a loop: the model chooses one tool call, the tool runs, and the result goes back to the model as an observation. The loop ends when the model gives a final answer or reaches a step limit. Every step is printed to the console and written to a JSONL file, so each decision and result can be checked afterwards.

This is a learning project. The goal is to understand how an agent loop, tool use and memory work by building them with the Python standard library, without an agent framework. Study notes for this work are in [learning-in-public](https://github.com/Adam-Xsi/learning-in-public).

## How the agent loop works

```text
goal
  |
  v
plan ........ the model writes 2 to 5 steps
  |
  v
 +----> act ........ the model picks one tool call, or gives the final answer
 |        |
 |        v
 |     tool ........ calculator or notes search runs
 |        |
 |        v
 +----- observe .... the result is stored in memory and shown to the model
  |
  v
answer
```

- **Plan.** One model call turns the goal into a list of steps.
- **Act.** On each step the model sees the goal, the plan, and all earlier actions and observations, and replies with one JSON object: a tool call or an answer.
- **Observe.** The tool result, or an error message if the call failed, is added to short-term memory.
- **Stop.** The run ends with an answer, after two replies in a row that cannot be parsed, on a model error, or at `max_steps` (6 by default).

The model replies in a small JSON text format instead of provider-specific function calling, so the same loop works with any chat model and with the offline scripted model.

## Quickstart

Requires Python 3.10 or newer. The package itself has no runtime dependencies; pytest is only needed for the tests.

```bash
git clone https://github.com/Adam-Xsi/GS-Agents.git
cd GS-Agents
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Offline example, no API key needed
python examples/basic_task.py

# Tests
pytest
```

To use a real model, copy `.env.example` to `.env` and fill in the key, base URL and model name of any OpenAI-compatible endpoint:

```bash
cp .env.example .env
python examples/basic_task.py --live --goal "How many wafers are in 4 lots of 25?"
```

`.env` is listed in `.gitignore`. Never commit real keys.

To save the trace as JSONL:

```bash
python examples/basic_task.py --trace traces/basic_task.jsonl
```

## Tools

| Tool | Arguments | What it does |
| --- | --- | --- |
| `calculator` | `expression` | Evaluates arithmetic (+, -, *, /, //, %, **, parentheses, `abs`, `round`, `min`, `max`, `sqrt`) by walking the parsed syntax tree. Only whitelisted operations run; names, attribute access and function calls outside the list are rejected. |
| `search_notes` | `query`, optional `max_results` | Keyword search over Markdown files in `examples/notes/`. Returns the best matching sections with file and heading. Files outside the notes folder, including symlinks that point outside it, are not read. |

To add a tool, register a function on a `ToolRegistry`:

```python
from gs_agents import Agent, ScriptedModel, ToolRegistry

registry = ToolRegistry()

@registry.add("word_count", "Count the words in a text.", {"text": "string"})
def word_count(text: str) -> str:
    return str(len(text.split()))
```

The tool name, description and parameters are shown to the model in the system prompt. A tool should return text. Invalid calls and tool errors are turned into an observation that starts with `Error:`, so the model can correct itself on the next step.

## Example trace

Output of `python examples/basic_task.py`, which runs offline with the scripted model:

```text
Goal: A lot holds 25 wafers. How many wafers are in 3 lots, and why do lithography bays use yellow light?
Model: scripted
Plan:
  1. Calculate 3 * 25 with the calculator.
  2. Search the notes for why lithography uses yellow light.
  3. Combine both results into the answer.
[step 1] Thought: The wafer count is arithmetic, so I use the calculator.
[step 1] Action: calculator(expression="3 * 25")
[step 1] Observation: 75
[step 2] Thought: The reason for yellow light should be in the notes.
[step 2] Action: search_notes(query="lithography yellow light")
[step 2] Observation: [lithography.md > Yellow light] Photoresist is sensitive to ultraviolet and blue light. Lithography bays use yellow light, which has those wavelengths filtered out, so the resist is not exposed before the mask pattern is projected.
[step 3] Thought: I have the wafer count and the explanation from the notes.
Answer: 3 lots hold 75 wafers. Lithography bays use yellow light because photoresist is sensitive to ultraviolet and blue light, and yellow light has those wavelengths filtered out.
```

The same run as JSONL, one event per line (shortened):

```json
{"kind": "action", "step": 1, "tool": "calculator", "args": {"expression": "3 * 25"}}
{"kind": "observation", "step": 1, "text": "75"}
{"kind": "answer", "text": "3 lots hold 75 wafers. ...", "step": 3}
```

In the offline example the model's replies are fixed in advance, so the trace shows the mechanics of the loop, not the reasoning of a real model.

## Project structure

```text
GS-Agents/
  README.md
  LICENSE
  requirements.txt
  pyproject.toml
  .env.example
  src/gs_agents/
    agent.py          # plan - act - observe loop
    planner.py        # prompts and parsing of model replies
    models.py         # OpenAI-compatible client, offline scripted model, .env loader
    memory.py         # short-term memory of one run
    trace.py          # step log for console and JSONL
    tools/
      __init__.py     # tool registry
      calculator.py
      search_notes.py
  examples/
    basic_task.py
    notes/            # sample Markdown notes
  tests/
```

## Limitations and safety notes

- **The offline example is scripted.** It proves that the loop, tools and trace work, but it says nothing about how well a real model plans or chooses tools.
- **Live mode has not been tested against a provider.** The OpenAI-compatible client uses the standard library and follows the documented `/chat/completions` format, but it has only been checked for configuration errors. Real models may reply in a format the parser rejects; after two such replies in a row the run stops.
- **Answers are not verified.** The agent does not check that the final answer follows from the observations. A model can ignore a tool result or state something the notes do not say.
- **Text protocol.** Tool calls are parsed from JSON in the reply. This keeps the code provider-independent, but it is less reliable than native function calling, which is a possible next step.
- **Prompt injection.** Notes are inserted into the model context as observations. A note that contains instructions could influence the model. Use notes you trust.
- **Tool scope.** The built-in tools only read local Markdown files and evaluate arithmetic. There are no tools that write files, run shell commands or access the network, and new tools should be reviewed before they are added, because the model decides when to call them.
- **Calculator limits.** Expressions are limited in length, exponent size and result size to avoid very slow or very large computations.
- **Memory is short-term.** It lasts for one run and is not saved.
- **Costs and data.** In live mode, prompts, including note excerpts, are sent to the configured endpoint and may be billed by the provider.

## Roadmap

- Test live mode with hosted and local OpenAI-compatible models and record real traces.
- Support native tool calling where the provider offers it.
- Add a check that compares the final answer with the observations.
- Add more read-only tools and a way to keep memory between runs.
- Relate the agent loop to reinforcement learning, the topic of week 8 in the study plan.

## Credits

The design borrows ideas from a few open projects, without copying code:

- [huggingface/smolagents](https://github.com/huggingface/smolagents): typed memory steps, a step limit with a clear stop, and a structured run result.
- [openai/swarm](https://github.com/openai/swarm): a small loop that maps tool names to functions and returns "tool not found" as a message to the model.
- [neural-maze/agentic-patterns-course](https://github.com/neural-maze/agentic-patterns-course): the Thought, Action, Observation format of the ReAct loop and tool descriptions derived for the prompt.
- [anthropics/claude-quickstarts](https://github.com/anthropics/claude-quickstarts): a loop that continues while the model asks for tools and stops when it answers in text.

The loop follows the ReAct pattern (Yao et al., 2022, [arXiv:2210.03629](https://arxiv.org/abs/2210.03629)).

## License

[MIT](LICENSE)
