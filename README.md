# sitegen: an agent team that builds product review pages on systeme.io

Type a product name and paste your affiliate link. Five agents research the product, plan the SEO, write the
page, fact-check it and find images. You review the preview, then the deploy agent builds the funnel page in
the product's systeme.io account.

```
product name ─► Research ─► SEO ─► Writer ─► Compliance ─► Images ─► (you review) ─► Deploy
                Tavily       Serper   LLM       LLM + Writer   Serper,             systeme.io MCP
                PubMed       LLM                               Unsplash            + saved browser sign-in
```

| Agent | What it does | Tools |
|---|---|---|
| Research | Runs 12 fixed web searches (official site, ingredients, price, refunds, side effects, reviews), writes a sourced fact dossier from the snippets in one request, then adds PubMed studies on the named ingredients | Tavily search, PubMed, LLM |
| SEO | Studies what ranks on Google and plans the keyword, title, meta description, URL path, outline and FAQ | Serper (Google results, People Also Ask, autocomplete), LLM |
| Writer | Writes each section, the FAQ and the disclaimers from the dossier and the SEO plan | LLM |
| Compliance | Checks every claim against the dossier and the content rules, then sends must-fix issues back to the writer | LLM |
| Images | Product shots from Google Images, accepted only when the image's title or page names the product (the vendor's own site first); lifestyle and ingredient photos from Unsplash. Checks that each image loads | Serper Images, Unsplash |
| Deploy | Creates the funnel and sales page, adds each section, sets the affiliate links, and checks the live page | systeme.io MCP |

Each agent's output is saved under `output/jobs/<job>/`. You can edit the SEO plan, the page and the image set
as JSON in the web app, and run any agent again.

## Setup

Works on macOS (Apple Silicon) and Linux. You need [uv](https://docs.astral.sh/uv/) (macOS: `brew install uv`).

```bash
git clone https://github.com/Akshat030307/Website_Generator.git
cd Website_Generator
uv sync                              # installs Python 3.14 and the dependencies
uv run playwright install chromium
cp .env.example .env                 # then fill in the keys below
scripts/local-llm.sh                 # starts the local AI model (or use Ollama, see "Ollama")
uv run sitegen-web                   # opens http://127.0.0.1:8765
```

| Key in `.env` | Needed for | Where to get it |
|---|---|---|
| `SYSTEME_IO_MCP` | Deploy | systeme.io: Settings, MCP & API keys, MCP keys (expires within 90 days) |
| `LLM_PROVIDER=local` or `ollama` | Research, SEO, Writer, Compliance | Nothing to sign up for: a model on your computer (llama.cpp via `scripts/local-llm.sh`, or Ollama). Or Groq, Claude or any OpenAI-compatible API: see "Swapping LLMs" |
| `TAVILY_API_KEY` | Research | tavily.com (free tier) |
| `SERPER_API_KEY` | SEO, Images | serper.dev (free credits) |
| `UNSPLASH_ACCESS_KEY` | Images | unsplash.com/developers (free). `PEXELS_API_KEY` is optional |

PubMed needs no key. **Agents and API keys** in the web app shows which keys are missing.

## systeme.io accounts

Each product gets its own systeme.io account, so its page lives at `productname.systeme.io`. On the
**systeme.io accounts** page, add each account's MCP key, then click **Sign in** once. A real browser window opens;
after you log in, only the session is saved, in `data/sessions/` with mode 600. Your password is never stored.

## What the deploy agent can and can't set

Checked against the live systeme.io MCP:

- **Works through the MCP:** the funnel, the sales page step, and the sections. Text blocks keep links, inline
  styles, external images, tables and FAQ structured data (JSON-LD), so the affiliate buttons are styled links
  inside text blocks.
- **Not available through the MCP or the API:** the page title, the meta description, the social image, the URL
  path, and image uploads. The deploy result lists them as a checklist you can copy. Automating them through the
  saved browser sign-in is the next piece of work.
- The MCP can't delete funnels. Remove test funnels in the dashboard.

## Content rules

All agents follow these rules: the page never says it's the official website, never invents reviews, ratings
or prices, presents vendor claims as claims, and always includes an affiliate disclosure and the FDA and
results disclaimers. The compliance agent enforces them before anything is published.

## Swapping LLMs

`src/sitegen/llm/` has one small class per provider behind a common `LLM` interface (`complete` and `complete_json`).

- `ollama`: any model in Ollama (see "Ollama").
- `local`: a model on this computer through llama.cpp's server (default `http://127.0.0.1:8081/v1`). Replies are
  constrained to the JSON schema by llama.cpp's grammar, and the context size is read from the server.
- `groq`: Groq (default model `openai/gpt-oss-120b`).
- `anthropic`: Claude via the official SDK (default model `claude-opus-5-5`).
- `openai`: any OpenAI-compatible endpoint (OpenAI, OpenRouter, Groq, DeepSeek, Ollama, vLLM) via `LLM_BASE_URL`.

**Small per-request limits.** Groq's free tier refuses any request over 8,000 tokens. The Groq adapter reads the
account's limit from Groq's response headers. When it's small, the writer writes two sections per request and
compliance checks two sections at a time. Research is always a single request over the search snippets.
A page then takes about 30-40 requests and 20-40 minutes, and the free tier allows about 100 requests a day.
On a paid Groq tier, or on Claude, each agent makes one or two requests and nothing changes in the code.
`LLM_MAX_INPUT_TOKENS` overrides the detected limit.

Set `LLM_PROVIDER`, `LLM_MODEL` and, if needed, `LLM_BASE_URL` and `LLM_API_KEY`. To add a provider, subclass `LLM`
and register it in `llm/__init__.py`. Structured output is checked against a JSON schema, and validation errors
are sent back to the model.

## Ollama

To use a model you run with [Ollama](https://ollama.com) (macOS: `brew install ollama`, or the Ollama app), for
example Gemma 4 E2B or Qwen3.5 4B:

```bash
ollama pull gemma4:e2b-it-qat        # or: ollama pull qwen3.5:4b
```

`.env`:

```bash
LLM_PROVIDER=ollama
LLM_MODEL=gemma4:e2b-it-qat          # any model from `ollama list`
# LLM_BASE_URL=http://127.0.0.1:11434   (the default)
# LLM_CONTEXT=16384                     (context window in tokens; capped at the model's maximum)
```

The app talks to Ollama's native API, not its OpenAI-compatible one, so that it can:
- **set the context window.** Otherwise Ollama uses a small default and silently cuts long prompts.
- **turn thinking off.** qwen3.5 thinks by default, which is slow and adds nothing here.
- **constrain every reply to the agent's JSON schema.**
- **keep memory use down.** It unloads the model every 8 requests, because Ollama keeps old prompts in RAM.

The Ollama app must be running. **Agents and API keys** in the web app tells you if it isn't, or if the model
hasn't been pulled yet. You don't need `scripts/local-llm.sh` with Ollama; that script is for llama.cpp.

**Other model servers** (LM Studio, vLLM, a llama.cpp you run yourself): use `LLM_PROVIDER=openai` with
`LLM_BASE_URL` and `LLM_MODEL`, and set `LLM_CONTEXT` to the model's context size, so the agents split their work
to fit a small context.

## Local model

By default the agents use Qwen3.5-4B (Q5_K_M, about 3 GB), served by llama.cpp's `llama-server` on
127.0.0.1:8081. One script starts it on either platform:

```bash
scripts/local-llm.sh            # start and wait until it's ready
scripts/local-llm.sh status
scripts/local-llm.sh stop       # frees the memory
```

- **macOS:** install llama.cpp once with `brew install llama.cpp`. The script runs it natively on the Apple GPU
  (Metal). The first start downloads the model from Hugging Face (`unsloth/Qwen3.5-4B-GGUF`) into llama.cpp's
  cache. Docker isn't used on a Mac, because Docker there can't reach the GPU. 8 GB of RAM is enough; 16 GB is
  comfortable.
- **Linux with an NVIDIA GPU and Docker:** the script runs the `ghcr.io/ggml-org/llama.cpp:server-cuda` image as
  the container `sitegen-llm`, capped at 3 GB of system RAM, and restarts it if it stops. It uses about 4 GB of
  GPU memory.
- **Linux without an NVIDIA GPU:** install llama.cpp and the script runs it on the CPU (slower).

Optional settings in `.env`:

| Setting | Default | What it does |
|---|---|---|
| `LOCAL_MODEL_FILE` | (none) | Use a `.gguf` you already have instead of downloading one |
| `LOCAL_MODEL_HF` | `unsloth/Qwen3.5-4B-GGUF:Q5_K_M` | Hugging Face `repo:quant` to download |
| `LOCAL_LLM_PORT` | `8081` | Port; change `LLM_BASE_URL` to match |
| `LOCAL_LLM_CTX` | `32768` | Context size in tokens |

The server always runs with `--cache-ram 0 --ctx-checkpoints 0`. By default llama.cpp keeps up to 8 GB of prompt
cache in system RAM, which once got the server killed for running out of memory in the middle of research. If
the server restarts mid-run, the app waits for it to come back and retries. Replies are constrained to each
agent's JSON schema by llama.cpp's grammar, which keeps a small model on track.

A 4B model writes noticeably weaker copy than a large cloud model, so read the compliance report and the
preview closely before deploying.

## Layout

```
src/sitegen/
  agents/        one file per agent, plus models.py (the data each agent hands on) and base.py (jobs, rules)
  tools/         Tavily, Serper, Pexels/Unsplash, PubMed clients
  systeme/       systeme.io MCP client (refuses delete/remove/send tools)
  llm/           provider adapters
  render.py      turns the page into sanitised HTML blocks and the preview
  orchestrator.py runs the agents in order
  accounts.py    systeme.io accounts and saved browser sessions
  web/           FastAPI app and the single-page UI (localhost only)
tests/           pipeline test with a stub LLM and stubbed tools: uv run pytest
```

## Claude Code integration

`.mcp.json` registers **systeme** (the key is read from `.env` by `scripts/mcp-systeme-headers.sh`) and
**playwright**. Approve both the first time Claude Code asks.
