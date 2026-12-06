# Adaptive Effort Plugin for Hermes Agent

Per-message reasoning effort for Hermes Agent. Each user message is scored for
complexity and a low/high/max reasoning control is injected for that turn only.
Three classifier backends (bge-m3 via Ollama, MiniLM via sentence-transformers,
or a dependency-free heuristic) and nine model families are supported.

**Status:** plugin manifest v2 with a real `llm_request` middleware (no
monkeypatching of Hermes internals). 114 tests pass, `hermes plugins validate`
and `hermes plugins doctor` pass, and request injection was verified end-to-end
against a local OpenAI-compatible provider.

> **Known limitation (Hermes 0.23.6):** the `llm_request` middleware does not
> receive an explicit `/reasoning` or `--reasoning` choice. The provider request
> already carries the resolved default (`reasoning_effort: medium`), so the
> plugin cannot distinguish an explicit override from the default and will
> override it per message. `respect_explicit_reasoning` only takes effect when a
> future Hermes version exposes `reasoning_config` in the request/context. See
> [User override](#user-override--known-limitation).

## What is modular here

```
adaptive_effort/
  config.py            Settings, env/settings precedence, validation
  middleware.py        llm_request callback + last-user-message extraction
  conversation.py      conversation-level effort carryover
  classification/      Classifier interface, heuristic, embedding backends
  scoring/             Deterministic heuristic scorer and scoring policy
  providers/           Model-family registry + per-family request mappers
  metrics.py           JSONL decision log
  cli.py               analyze-metrics CLI
__init__.py            Hermes entry point (thin)
```

The root `__init__.py` bootstraps the repo root on `sys.path` so the hyphenated
directory name is still importable by tools that load the entry point as a
top-level module. The implementation lives in the `adaptive_effort` package and
can be imported, tested, or reused independently.

## Install

### From this repo (local development / testing)

`hermes plugins install` does not accept a local path — it treats a path as
owner/repo. For a local checkout, use a throwaway `HERMES_HOME` and a symlink:

```bash
cd ~/programming/python/hermes-plugin-adaptive-effort
./install.sh --bge-m3        # or --minilm / --heuristic

export HERMES_HOME="$HOME/.hermes/cache/scratch/arte-dev"
mkdir -p "$HERMES_HOME/plugins"
ln -s "$PWD" "$HERMES_HOME/plugins/adaptive-effort"
HERMES_HOME="$HERMES_HOME" hermes plugins enable hermes-plugin-adaptive-effort
HERMES_HOME="$HERMES_HOME" hermes chat --query "hello"
```

Replace the temp `HERMES_HOME` with your main profile if you want the plugin
there; back up `config.yaml` first. Plugins are opt-in — enable it explicitly.

### From GitHub

```bash
hermes plugins install viz-A-viz/hermes-plugin-adaptive-effort --enable
```

Then restart Hermes (`hermes gateway restart` or relaunch the CLI).

### `install.sh`

```bash
./install.sh              # bge-m3 via Ollama (default, recommended)
./install.sh --minilm     # sentence-transformers + numpy
./install.sh --heuristic  # no setup, heuristic only
```

It sets up the classifier backend, not the plugin itself. For MiniLM it runs
`pip install --user`; the Hermes interpreter sees
`~/.local/lib/python3.14/site-packages`. If you run Hermes in a venv, install
the dependencies into that environment instead.

## Backends

| Backend | Accuracy | Latency (Pi 5) | RAM | Dependencies |
|---|---|---|---|---|
| **bge-m3 via Ollama** | Best | ~50ms | ~1.1 GB | Ollama + `ollama pull bge-m3` |
| **MiniLM** (sentence-transformers) | Good | ~60–200ms | ~500 MB | `pip install sentence-transformers numpy` |
| **Heuristic** | Baseline | <1ms | 0 | None |

- **bge-m3** is 1024-dimensional, needs Ollama running and the model pulled.
  The repo ships reference embeddings, not the model.
- **MiniLM** is 384-dimensional and auto-downloads from Hugging Face on first
  use.
- **Heuristic** is always available, pure Python, and dependency-free.

Force a backend with `ADAPTIVE_EFFORT_BACKEND=bge_m3|minilm|heuristic`
(`auto` tries bge-m3, then MiniLM, then heuristic).

## Supported model families

| Model family | Low | High | Max |
|---|---|---|---|
| Kimi K3 | thinking off | `reasoning_effort: high` | `reasoning_effort: max` |
| GLM-5.2 | thinking off | `reasoning_effort: high` | `reasoning_effort: max` |
| GLM-4.5+ | thinking off | thinking on | thinking on |
| OpenAI GPT-5+ | `reasoning_effort: minimal` | `reasoning_effort: medium` | `reasoning_effort: high` |
| DeepSeek V4 | thinking off | `reasoning_effort: high` | `reasoning_effort: max` |
| Grok 4+ | `reasoning.effort: low` | `reasoning.effort: high` | `reasoning.effort: high` |
| Gemini 2.5 | `thinkingBudget: 128` | `thinkingBudget: 8192` | `thinkingBudget: 24576` |
| Gemini 3+ | `thinkingLevel: low` | `thinkingLevel: medium` | `thinkingLevel: high` |
| Qwen 3+ | `enable_thinking: false` | `enable_thinking: true` | `enable_thinking: true` |

Unsupported models are skipped silently — no errors, no interference. The
registry order matters: specific families (GLM-5.2, Kimi) are tested before
their catch-alls.

## How the decision is made

**Heuristic scorer** — eight additive signals, clamped to `[-1, 1]`:

| Dimension | Looks for | Impact |
|---|---|---|
| Length | <15 words, >150, >400 | −0.05 … +0.15 |
| Code | code syntax/terms, code blocks, file paths | +0.05 … +0.25 |
| Reasoning markers | "analyze", "compare", "step by step", "debug" | +0.10 … +0.30 |
| Technical terms | API, docker, git, database, architecture | +0.08 … +0.15 |
| Simple indicators | greetings, "what is", "thanks" | −0.05 … −0.20 |
| Multi-step patterns | "first…then", numbered steps | +0.08 … +0.15 |
| Complex task verbs | "implement", "create", "deploy", "migrate" | +0.15 … +0.30 |
| Questions | 3+ questions | +0.10 |

Previous user turns add a small +0.05 context boost when they were complex.
Keyword lists are bilingual (English/Russian).

**Embedding backends** compare the message against pre-encoded reference texts
for the three tiers, aggregate the top matches, and use a margin check for
ambiguous cases.

**Policy:** score `< low_below` → low, `< high_below` → high, otherwise max.
Defaults: `low_below = 0.0`, `high_below = 0.15`. Both are configurable per
environment or plugin settings.

## Conversation carryover

By default the plugin also considers previous user messages in the same
session. Each previous message is scored with the fast heuristic classifier
(not the embedding model, to keep turns cheap), and its effort is combined
with the current score:

- **`max`** (default): final effort = max(current, highest previous effort). A
  short follow-up in a complex thread stays high/max.
- **`weighted`**: recency-weighted average of previous efforts (default decay
  0.75); recent messages count more. The current effort remains a floor.
- **`mean`**: simple average of previous efforts.

`conversation_history_turns=0` means all previous user messages, up to
`conversation_history_cap` (default 100). Set it to N to use only the last N
user turns. Set `conversation_effort=false` to disable the feature. The current
message's own effort is never lowered.

The metrics line includes a `conversation:` signal, for example
`conversation: previous=2 [max,low] -> max (mode=max)`.

Cybersecurity example: after two max-effort questions (zero-trust architecture,
threat model/penetration test), a short "Was ist ein VPN?" still routes to max
with the default `max` mode, not low. Use `weighted` or `mean` if you prefer a
softer blend that follows the mix of the whole history instead of a hard floor.

## Configuration

Environment variables take precedence over plugin settings; plugin settings
take precedence over defaults.

| Setting | Environment variable | Default |
|---|---|---|
| Enabled | `ADAPTIVE_EFFORT_ENABLED` | `true` |
| Backend | `ADAPTIVE_EFFORT_BACKEND` | `auto` |
| Low threshold | `ADAPTIVE_EFFORT_LOW_BELOW` | `0.0` |
| High threshold | `ADAPTIVE_EFFORT_HIGH_BELOW` | `0.15` |
| History turns | `ADAPTIVE_EFFORT_HISTORY_TURNS` | `3` |
| Conversation carryover | `ADAPTIVE_EFFORT_CONVERSATION_EFFORT` | `true` |
| Conversation history | `ADAPTIVE_EFFORT_CONVERSATION_HISTORY_TURNS` | `0` (all up to cap) |
| Conversation cap | `ADAPTIVE_EFFORT_CONVERSATION_HISTORY_CAP` | `100` |
| Conversation aggregation | `ADAPTIVE_EFFORT_CONVERSATION_AGGREGATION` | `max` |
| Conversation decay | `ADAPTIVE_EFFORT_CONVERSATION_DECAY` | `0.75` |
| Metrics enabled | `ADAPTIVE_EFFORT_METRICS_ENABLED` | `true` |
| Log message text | `ADAPTIVE_EFFORT_LOG_MESSAGE_CONTENT` | `true` |
| Metrics path | `ADAPTIVE_EFFORT_METRICS_PATH` | `~/.hermes/logs/adaptive-effort.jsonl` |
| Ollama URL | `ADAPTIVE_EFFORT_OLLAMA_BASE_URL` | `http://localhost:11434` |
| Ollama timeout | `ADAPTIVE_EFFORT_OLLAMA_TIMEOUT` | `10.0` |
| bge-m3 model | `ADAPTIVE_EFFORT_BGE_M3_MODEL` | `bge-m3` |
| MiniLM model | `ADAPTIVE_EFFORT_MINILM_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| Respect explicit reasoning | `ADAPTIVE_EFFORT_RESPECT_EXPLICIT_REASONING` | `true` (no-op on 0.23.6) |

The full schema is in `plugin.yaml`; `hermes plugins validate .` checks that the
manifest, config shape, middleware declaration, and registrations agree.

## Metrics

Every routing decision is appended to the metrics file (default
`~/.hermes/logs/adaptive-effort.jsonl`). Each line contains the session, model,
message length, score, signals, chosen effort, whether a value was injected, and
the backend. Disable message content with
`ADAPTIVE_EFFORT_LOG_MESSAGE_CONTENT=false`.

```bash
python3 ~/programming/python/hermes-plugin-adaptive-effort/analyze_metrics.py
python3 ~/programming/python/hermes-plugin-adaptive-effort/analyze_metrics.py --dist
python3 ~/programming/python/hermes-plugin-adaptive-effort/analyze_metrics.py --last 20
python3 ~/programming/python/hermes-plugin-adaptive-effort/analyze_metrics.py --effort max
```

For an installed copy, use `~/.hermes/plugins/adaptive-effort/analyze_metrics.py`
(or the directory Hermes installed it to).

## User override / known limitation

The plugin is designed to be **per-message**: it overrides the resolved session
default for each user message, so a simple question is cheap and a complex task
gets full reasoning.

Hermes 0.23.6 does not expose an explicit `/reasoning` or `--reasoning` choice
to `llm_request` middleware. In an end-to-end test, both `--reasoning high` and
`--reasoning none` arrived at the middleware as the default
`reasoning_effort: medium`, so the plugin cannot tell an explicit override from
the default and applies its own tier. `respect_explicit_reasoning` is therefore
a no-op on this Hermes version; it is kept for future versions that pass
`reasoning_config` in the request/context.

If you need a hard per-session override, disable the plugin for that session
(`ADAPTIVE_EFFORT_ENABLED=false`, or `hermes plugins disable
hermes-plugin-adaptive-effort`) and set the reasoning level in Hermes.

## Troubleshooting

**Plugin not working after restart?**
- Check it is enabled: `hermes plugins list` (look for
  `hermes-plugin-adaptive-effort`).
- Restart the gateway or relaunch the CLI; plugins load at startup.
- Check logs: `grep adaptive-effort ~/.hermes/logs/gateway.log`.
- Run `hermes plugins validate .` and `hermes plugins doctor .` from the repo.

**bge-m3 not detected?**
- `ollama list` should show `bge-m3`; pull it with `ollama pull bge-m3`.
- Ollama must be reachable at `ADAPTIVE_EFFORT_OLLAMA_BASE_URL`.
- The first request may take 10–15s (cold model load); the plugin falls back to
  MiniLM or heuristic if Ollama is unavailable.

**Embedding classifier not loading?**
- The plugin falls back silently to the heuristic backend when no embedding
  model is available; check the metrics `backend` field to see which one ran.

**Want to disable for one model?**
- The plugin does not support per-model allow/deny in this version. Disable it
  globally or adjust the score thresholds/backends. (A per-model exclusion list
  is a natural next extension.)

## Development

```bash
cd ~/programming/python/hermes-plugin-adaptive-effort
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt pytest
.venv/bin/python -m pytest -q
hermes plugins validate .
hermes plugins doctor .
```

The test suite covers scoring, classification, config precedence, provider
mappers, metrics, middleware extraction, and the CLI. The plugin has no core
Python dependencies; embedding backends are optional imports.

## License

MIT