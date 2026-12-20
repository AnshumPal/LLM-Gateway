# LLM Gateway

A backend service in Python and FastAPI that sits between client apps and several Large Language
Model providers (**OpenAI**, **Groq**, and a **local model** through Ollama). Apps call **one
OpenAI-compatible endpoint**. The gateway decides which provider handles the request, streams
the answer back token by token, and over the next phases adds failover, rate limits, cost
tracking, semantic caching and benchmarks.

> **Status: Phase 1 (Core Routing & Streaming) is complete.** This README documents Phase 1 in
> depth: what was built, how it is tested, why each technology and design was chosen over the
> alternatives, and how it sets up the next phases.

---

## Table of contents

1. [Roadmap](#1-roadmap)
2. [Phase 1 scope and "done when"](#2-phase-1-scope-and-done-when)
3. [Quickstart](#3-quickstart)
4. [API reference](#4-api-reference)
5. [Architecture](#5-architecture)
6. [Code walkthrough](#6-code-walkthrough)
7. [Testing](#7-testing)
8. [Design decisions and the alternatives we considered](#8-design-decisions-and-the-alternatives-we-considered)
9. [How Phase 1 shapes the next phases](#9-how-phase-1-shapes-the-next-phases)
10. [Known limitations of Phase 1](#10-known-limitations-of-phase-1)

---

## 1. Roadmap

| Phase | Theme | Builds | Status |
|---|---|---|---|
| **1** | Core Routing & Streaming | OpenAI-compatible `/v1/chat/completions`, one provider interface for OpenAI / Groq / local, SSE streaming | ✅ **Done** |
| 2 | Reliability & Fallback | Timeouts, retries with exponential backoff, fallback chain (e.g. Groq → OpenAI → Local) on 429 / 5xx / timeouts | Next |
| 3 | Guardrails, Usage & Cost | PostgreSQL (API keys, users, request/cost logs), Redis rate limiting per key, async token and cost accounting | Planned |
| 4 | Semantic Caching & Workers | Prompt embeddings + Redis vector search to answer rephrased prompts from cache; background workers for batch jobs and logging | Planned |
| 5 | Containers & Load Testing | `docker-compose.yml` for the whole stack; Locust tests for p95 latency, RPS and cache hit rate | Planned |

**The problem it solves.** Connecting each app directly to each provider means tight coupling
(every app re-implements every SDK), outages that break the app when one provider is down,
runaway bills, and paying again for repeated questions. A gateway fixes all four in one place.

---

## 2. Phase 1 scope and "done when"

**Goal:** a working unified API endpoint that talks to multiple providers.

| Requirement | Where it lives | How it is verified |
|---|---|---|
| FastAPI with an OpenAI-compatible `/v1/chat/completions` | `app/api/chat.py`, `app/schemas/request.py`, `app/schemas/response.py` | `tests/integration/test_api.py` drives the gateway with the **official OpenAI SDK** as the client |
| OpenAI, Groq and the local model behind one provider interface | `app/providers/` | `tests/unit/test_openai_compatible.py` (fake SDK clients), `tests/live/test_live.py` (real providers) |
| SSE streaming, token by token | `app/services/streaming.py` | `tests/integration/test_api.py` + manual timing check over a real socket (below) |

**Done when:** *"One API call can hit OpenAI, Groq, or the local model and stream text back
cleanly."* The same request reaches any of the three providers by changing only `model`:

```jsonc
{"model": "smart", ...}   // -> openai/gpt-4o-mini
{"model": "fast",  ...}   // -> groq/llama-3.1-8b-instant
{"model": "local", ...}   // -> local/llama3.2 (Ollama)
```

Run `python scripts/smoke_test.py` with your keys set and Ollama running to watch all three
stream through the gateway (see [Quickstart](#3-quickstart)).

**Out of scope for Phase 1, on purpose.** These come in later phases: failover and retries
(Phase 2), authentication, rate limits and cost logs (Phase 3), caching and background
workers (Phase 4), Docker and load tests (Phase 5). Tool and function calling, images and
`n > 1` are not supported yet.

---

## 3. Quickstart

Requires Python 3.11+ (developed on 3.13). Commands are for PowerShell on Windows; on
macOS or Linux, activate with `source .venv/bin/activate` instead.

```powershell
cd llm-gateway
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
Copy-Item .env.example .env   # then put your OPENAI_API_KEY / GROQ_API_KEY in .env
```

**Local model (optional).** Install [Ollama](https://ollama.com), then pull the model the
`local` alias points at:

```powershell
ollama pull llama3.2
```

Ollama serves an OpenAI-compatible API at `http://localhost:11434/v1`, which is the default
`LOCAL_BASE_URL`.

**Run the gateway**

```powershell
uvicorn app.main:app --reload --port 8000
```

Open http://127.0.0.1:8000/docs for interactive Swagger docs.

**Try it**

```powershell
# Non-streaming (the mock provider needs no keys)
curl.exe -s http://127.0.0.1:8000/v1/chat/completions -H "content-type: application/json" `
  -d '{\"model\":\"mock\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}'

# Streaming: -N turns off curl's buffering so you see tokens arrive
curl.exe -sN http://127.0.0.1:8000/v1/chat/completions -H "content-type: application/json" `
  -d '{\"model\":\"fast\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Tell me a joke\"}]}'

# Stream from every provider with the official OpenAI SDK as the client
python scripts/smoke_test.py               # mock, fast, smart, local
python scripts/smoke_test.py smart local   # just these
```

Any OpenAI client works by changing only its base URL:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused-until-phase-3")
for event in client.chat.completions.create(
    model="fast", messages=[{"role": "user", "content": "Hi"}], stream=True
):
    if event.choices:
        print(event.choices[0].delta.content or "", end="", flush=True)
```

> On Windows, use `127.0.0.1` rather than `localhost`. Python clients try IPv6 `::1` first and
> can lose about 2 seconds before falling back to IPv4. This is a client-side delay, not the
> gateway's.

### Configuration

All settings are environment variables (or `.env`), read by `app/core/config.py`:

| Variable | Default | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | *(unset)* | Turns on the `openai` provider |
| `OPENAI_BASE_URL` | *(unset)* | Optional OpenAI-compatible proxy or endpoint |
| `GROQ_API_KEY` | *(unset)* | Turns on the `groq` provider |
| `LOCAL_ENABLED` | `true` | Turns on the `local` provider |
| `LOCAL_BASE_URL` | `http://localhost:11434/v1` | Any OpenAI-compatible local server |
| `MOCK_ENABLED` | `true` | Turns on the offline `mock` provider |
| `MOCK_LATENCY_MS` | `50` | Simulated delay before the mock's first token |
| `ROUTE_ALIASES` | see `.env.example` | JSON map of friendly names to `provider/model` |
| `DEFAULT_MODEL` | `fast` | Used when a request has no `model` |
| `REQUEST_TIMEOUT_S` | `60` | Longest silence allowed between bytes from a provider |
| `CONNECT_TIMEOUT_S` | `5` | TCP/TLS connect timeout |
| `LOG_LEVEL` | `INFO` | |

---

## 4. API reference

### `POST /v1/chat/completions`

This is OpenAI's Chat Completions API. Request fields the gateway reads and forwards:
`model`, `messages`, `stream`, `stream_options.include_usage`, `temperature`, `top_p`,
`max_tokens`, `stop`, `seed`, `presence_penalty`, `frequency_penalty`, `user`. Other OpenAI
fields are ignored rather than rejected, so existing clients keep working.

**Choosing a model.** `model` accepts:

| Form | Example | Resolves to |
|---|---|---|
| Alias | `fast` | `groq/llama-3.1-8b-instant` (from `ROUTE_ALIASES`) |
| `provider/model` | `openai/gpt-4o` | provider `openai`, model `gpt-4o` |
| Model ids containing `/` or `:` | `groq/meta-llama/llama-4-scout-17b-16e-instruct`, `local/llama3.2:3b` | Only the **first** `/` splits |
| Omitted | | `DEFAULT_MODEL` |

Mock models for testing: `mock/echo-1`, `mock/fail` (fails before the first token),
`mock/fail-midstream`, `mock/rate-limited`, `mock/slow`.

**Non-streaming response.** OpenAI's `chat.completion` object, plus an extra `x_gateway` field
(OpenAI SDKs ignore unknown fields):

```json
{
  "id": "chatcmpl-6f1c…", "object": "chat.completion", "created": 1797533160,
  "model": "gpt-4o-mini-2024-07-18",
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi!"}, "finish_reason": "stop"}],
  "usage": {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12},
  "x_gateway": {"provider": "openai", "route": "openai/gpt-4o-mini", "latency_ms": 412.3, "usage_estimated": false}
}
```

**Streaming response** (`"stream": true`). `text/event-stream`, one `data:` line per event,
exactly as OpenAI sends it:

```
data: {"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}],...}
data: {"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Hel"},"finish_reason":null}],...}
data: {"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":null}],...}
data: {"object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],...}
data: {"object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}   <- only with stream_options.include_usage
data: [DONE]
```

**Response headers:** `X-Request-ID` (on every response; a valid incoming one is reused),
`X-Gateway-Provider`, `X-Gateway-Model`.

### Errors

Every error uses OpenAI's shape, so OpenAI SDKs raise their usual typed exceptions:

```json
{"error": {"message": "groq: rate limit exceeded", "type": "server_error", "code": "provider_rate_limited",
           "param": null, "provider": "groq", "upstream_status": 429}}
```

| Situation | HTTP | `code` | Why this status |
|---|---|---|---|
| Malformed request | 400 | `invalid_request` | OpenAI uses 400, not FastAPI's default 422 |
| Unknown model or provider | 404 | `model_not_found` | Matches OpenAI |
| Known provider with no key, or disabled | 503 | `provider_not_configured` | The server's setup is at fault, not the request |
| Provider returned 429 | 429 | `provider_rate_limited` | The client should back off |
| Provider timed out | 504 | `provider_timeout` | Standard gateway timeout |
| Provider unreachable or 5xx | 502 | `provider_unreachable` / `provider_error` | Bad upstream |
| Provider rejected **our** key (401/403) | 502 | `provider_auth_failed` | The client's request was fine; returning 401 would wrongly tell them to fix *their* credentials |
| Provider rejected the request (400/422) | 400 | `provider_rejected_request` | The request itself was invalid |

**Errors during a stream.** If the provider fails **before the first token**, the client gets
one of the HTTP errors above. If it fails **after** tokens have been sent, the 200 status is
already on the wire, so the gateway sends an SSE `error` event and ends the stream **without**
`[DONE]`. The OpenAI SDK raises `APIError` in that case. See [§8.9](#89-two-error-zones-for-streaming).

### `GET /v1/models`

Lists the aliases and whether each is usable right now (`available: false` when its provider
has no key).

### `GET /health`

`{"status": "ok", "version": "0.1.0", "providers": ["groq", "local", "mock", "openai"]}`

---

## 5. Architecture

```mermaid
flowchart LR
    C["Client app<br/>(any OpenAI SDK)"] -->|POST /v1/chat/completions| MW[RequestIDMiddleware]
    MW --> EP["chat endpoint<br/>app/api/chat.py"]
    EP --> RES["ModelResolver<br/>services/routing.py"]
    EP -->|stream=false| CMP["provider.complete()"]
    EP -->|stream=true| OS["open_stream()<br/>waits for first chunk"] --> SSE["sse_events()<br/>OpenAI SSE format"]
    subgraph Providers["LLMProvider interface"]
      OA["OpenAICompatibleProvider<br/>openai SDK"]
      GQ["OpenAICompatibleProvider<br/>groq SDK"]
      LO["OpenAICompatibleProvider<br/>openai SDK -> Ollama"]
      MK["MockProvider<br/>offline"]
    end
    CMP --> Providers
    OS --> Providers
    OA --> OAI[(OpenAI API)]
    GQ --> GROQ[(Groq API)]
    LO --> OLL[(Ollama :11434)]
```

### Request lifecycle: streaming

```mermaid
sequenceDiagram
    participant C as Client
    participant G as Gateway
    participant P as Provider
    C->>G: POST /v1/chat/completions (stream=true)
    G->>G: validate (Pydantic), resolve model
    G->>P: chat.completions.create(stream=True)
    Note over G,P: Zone 1: nothing sent to client yet.<br/>Failure here -> HTTP 429/502/504.<br/>(Phase 2 fails over here.)
    P-->>G: first token
    G-->>C: 200 OK + headers, role chunk, first token
    loop each token
        P-->>G: delta
        G-->>C: data: {chunk}
    end
    Note over G,C: Zone 2: failure here -> SSE error event, no [DONE]
    P-->>G: finish + usage
    G-->>C: finish chunk, [usage chunk], data: [DONE]
    Note over C,P: Client disconnects mid-stream -> generator closed -><br/>upstream HTTP response closed -> provider stops generating
```

---

## 6. Code walkthrough

### Folder structure

The code is grouped by **layer**. Each folder has one job, and a request flows top to bottom
through them:

```
llm-gateway/
├── app/
│   ├── main.py                  Entry point: create_app() wires everything together
│   │
│   ├── api/                     1. HTTP layer: endpoints only, no business logic
│   │   ├── chat.py                 POST /v1/chat/completions
│   │   ├── models.py               GET  /v1/models
│   │   └── health.py               GET  /health
│   │
│   ├── schemas/                 2. The OpenAI wire format
│   │   ├── request.py              ChatRequest / ChatMessage: what we accept and validate
│   │   └── response.py             Builds completion, stream-chunk and SSE payloads
│   │
│   ├── services/                3. Gateway logic
│   │   ├── routing.py              ModelResolver: "fast" -> (groq, llama-3.1-8b-instant)
│   │   └── streaming.py            open_stream() (wait for first token) + sse_events()
│   │
│   ├── providers/               4. LLM backends behind one interface
│   │   ├── base.py                 The contract: LLMProvider, Completion, StreamChunk, Usage, ProviderError
│   │   ├── openai_compatible.py    One adapter for OpenAI, Groq and Ollama + SDK error mapping
│   │   ├── mock.py                 Offline provider with failure modes for tests and demos
│   │   └── registry.py             build_providers(settings): registers only configured providers
│   │
│   └── core/                    App-wide plumbing used by every layer
│       ├── config.py               Settings from env / .env (pydantic-settings)
│       ├── errors.py               Error -> HTTP status + OpenAI error shape
│       └── middleware.py           X-Request-ID on every response
│
├── tests/
│   ├── conftest.py              Shared pytest fixtures (app, client)
│   ├── fakes.py                 Test doubles: RecordingProvider, BrokenProvider, parse_sse()
│   ├── unit/                    Fast, isolated: one module at a time
│   ├── integration/             The whole app over HTTP, in-process
│   └── live/                    Real providers (opt-in, costs tokens)
│
├── scripts/
│   └── smoke_test.py            Streams a prompt through the running gateway per provider
│
├── .env.example                 Copy to .env and fill in keys
├── requirements.txt             Runtime dependencies
├── requirements-dev.txt         + test dependencies
└── pytest.ini
```

**How a request moves through the folders:**

```
client -> core/middleware -> api/chat -> schemas/request (validate)
       -> services/routing (pick provider) -> providers/* (call the LLM)
       -> services/streaming + schemas/response (format the answer) -> client
```

**The dependency rule.** Imports only point *down* this list: `api` → `services` →
`providers` → `schemas` / `core`. A provider never imports from `api` or `services`, and
nothing outside `providers/` imports an SDK. That keeps each folder understandable on its
own, and tells you where new code goes:

| Adding… | Goes in |
|---|---|
| A new endpoint | `app/api/` + one `include_router` line in `main.py` |
| A new LLM provider (e.g. Anthropic) | `app/providers/` + register it in `registry.py` |
| Fallback chains (Phase 2) | `app/services/` |
| Database / Redis clients (Phase 3) | `app/db/` and `app/core/` |
| Cache logic (Phase 4) | `app/services/` |

### The provider contract (`app/providers/base.py`)

This is the most important file. Everything outside `app/providers/` depends only on this:

```python
class LLMProvider(ABC):
    name: str
    async def complete(self, request: ChatRequest, model: str) -> Completion: ...
    def stream(self, request: ChatRequest, model: str) -> AsyncIterator[StreamChunk]: ...
    async def aclose(self) -> None: ...
```

- `Completion` holds `text`, `finish_reason`, `usage` and the model name the provider reported.
- `StreamChunk` holds a `delta`. The last chunk carries `finish_reason` and `usage`.
- `Usage` holds token counts plus `estimated: bool`, set when the provider didn't report usage
  and we fell back to about 4 characters per token.
- `ProviderError` is the **only** exception a provider may raise. It has a `kind` (`timeout`,
  `connection`, `rate_limited`, `auth`, `bad_request`, `not_found`, `upstream_error`), the
  upstream `status_code`, and a `retryable` property.

### One adapter, three providers (`app/providers/openai_compatible.py`)

OpenAI, Groq and Ollama all speak the Chat Completions wire format, and the `openai` and `groq`
SDKs share the same client surface (`client.chat.completions.create(...)`). So
`OpenAICompatibleProvider` takes a client and covers all three. The real differences are small
and handled by configuration or tolerant parsing:

| Difference | Handled by |
|---|---|
| Groq reports streaming usage in `chunk.x_groq.usage`; OpenAI and Ollama use `chunk.usage` after `stream_options={"include_usage": true}` | `request_stream_usage=False` for Groq, and the parser reads both places |
| Some servers send no usage at all | Estimate from text length and mark `usage.estimated = True` |
| Each SDK raises its own exception classes; openai ≥ 3 uses its own HTTP stack (`httpx2`) while groq uses `httpx` | `map_error()` turns all of them into a `ProviderError` |
| Empty "role only" or keep-alive chunks | Skipped, so the first chunk yielded is the first real token, which keeps time-to-first-token accurate |

When a stream ends for **any** reason, including the client disconnecting, the `finally` block
calls `upstream.close()`. This closes the HTTP connection to the provider so it stops
generating tokens you would still pay for.

### Routing (`app/services/routing.py`)

`ModelResolver.resolve(model)` returns a `(Target, LLMProvider)` pair. It tells apart a provider
that **doesn't exist** (404, the client's mistake) from one that **exists but isn't configured**
(503, the operator's mistake), because each needs a different fix.

### Streaming (`app/services/streaming.py`)

`open_stream()` starts the provider stream and **waits for the first chunk before returning**.
Only then does the endpoint build the `StreamingResponse`. `sse_events()` turns chunks into
OpenAI SSE lines and handles the three ways a stream can end: success, provider error
(in-band `error` event), or client disconnect (closes upstream, logs `client_disconnected`).
It logs one summary line per stream with time-to-first-token, total time and usage. Phase 3
will turn that line into a database row.

### Errors (`app/core/errors.py`)

One place maps every failure to an HTTP status and OpenAI's error body (table in §4).
FastAPI's 422 validation errors become 400s with a readable message.

### App factory (`app/main.py`)

`create_app(settings=None, providers=None)` builds everything and stores it on `app.state`.
Production runs the module-level `app = create_app()`. Tests call `create_app()` with fake
providers. Provider HTTP clients are closed in the lifespan shutdown hook.

---

## 7. Testing

```powershell
pytest                                # 55 offline tests, no keys or network needed (~10 s)
pytest tests/unit                     # just the unit tests (<1 s)
pytest tests/integration -k stream    # a subset
$env:LIVE_TESTS = "1"; pytest -m live # real providers; each is skipped if its key or server is missing
```

### Strategy

The test suite has three layers. The bulk is fast and fully offline, so it runs on every
change, with no API keys or spend, and gives the same result every time.

| Layer | File | What it proves | How |
|---|---|---|---|
| Unit | `unit/test_schemas.py` | Validation rules; only client-set params are forwarded; unknown OpenAI params are ignored; content-part messages work | Pure Pydantic |
| Unit | `unit/test_routing.py` | Aliases, `provider/model`, model ids containing `/` and `:`, default model, 404 vs 503 | Resolver with mock providers |
| Adapter | `unit/test_openai_compatible.py` | Parameters forwarded to the SDK; responses and usage mapped (OpenAI style, Groq `x_groq` style, missing → estimated); errors before and during a stream normalized; **upstream closed on disconnect**; the full `map_error` table using the **real** `openai` and `groq` exception classes | A fake SDK client (`FakeClient`, `FakeStream`). No HTTP mocking needed, because the adapter only touches `client.chat.completions.create` |
| API (in-process) | `integration/test_api.py` | Response shapes, SSE event order, `[DONE]`, usage chunk only when asked for, the two error zones, status codes, request ID echo, `/v1/models`, `/health` | `httpx.ASGITransport` runs the real app in-process with mock and scripted providers |
| Compatibility | `integration/test_api.py` (`test_openai_sdk_*`) | **The official OpenAI SDK** works against the gateway unchanged: plain and streaming calls, `include_usage`, typed `NotFoundError` / `RateLimitError`, and `APIError` raised on a mid-stream failure | The SDK's HTTP client is given the in-process transport |
| Live (opt-in) | `live/test_live.py` | Each real provider answers through the gateway, both plain and streaming | Skipped per provider when its key or local server is missing |

### Manual check: does streaming really stream?

In-process test transports **buffer** the whole response, so they prove *format* but not
*timing*. To check timing, run the server and timestamp each SSE line as it arrives:

```powershell
$env:MOCK_LATENCY_MS = "300"; uvicorn app.main:app --port 8765
# in another terminal:
curl.exe -sN http://127.0.0.1:8765/v1/chat/completions -H "content-type: application/json" `
  -d '{\"model\":\"mock\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"stream these words one by one\"}]}'
```

During development, the chunks arrived spread over time (about 16 ms apart, matching the
mock's per-token delay) rather than all at once. That confirms nothing between the provider
and the socket buffers the stream.

### What is deliberately not tested yet

- Real provider latency or throughput. That is Phase 5 (Locust).
- Failover behaviour. Phase 2 will add tests that use `mock/fail`, `mock/rate-limited` and
  `mock/slow`, which already exist for this purpose.

---

## 8. Design decisions and the alternatives we considered

Each decision lists the options we had, what we picked, and why. These are also the questions
an interviewer is most likely to ask.

### 8.1 Web framework: **FastAPI**

| Option | Verdict |
|---|---|
| **FastAPI** ✅ | Async-native (ASGI), so one process can hold thousands of slow, mostly idle LLM streams. Pydantic validation and OpenAPI docs come free. `StreamingResponse` handles SSE. It's what the job descriptions ask for. |
| Flask | Synchronous WSGI by default. Each open stream ties up a worker thread, which is the wrong model for long-lived LLM streams. Async support is bolted on. |
| Django + DRF | Too heavy for a stateless proxy (ORM, admin, templates). Async streaming is possible but awkward. |
| Litestar / Starlette alone | Technically comparable (FastAPI *is* Starlette underneath). Smaller ecosystem and less familiar to reviewers. |
| Node.js (Express/Fastify) or Go | Excellent at proxying I/O, and Go would be faster. But the AI ecosystem (SDKs, tokenizers, embeddings in Phase 4) is strongest in Python, and the project brief specifies Python. |

**Why async matters here.** An LLM call spends roughly 99% of its time waiting on the network.
Async lets one event loop multiplex all those waits instead of keeping a thread per request.

### 8.2 API shape: **OpenAI-compatible**, not a custom schema

| Option | Verdict |
|---|---|
| **Mirror OpenAI's Chat Completions API** ✅ | The industry's de facto standard. Every OpenAI SDK, LangChain, LlamaIndex and most tools work by changing only `base_url`. No client library to write. Groq and Ollama already use it upstream, so there is little to translate. |
| Custom schema (e.g. `{prompt, provider}`) | Simpler on day one, but every client needs bespoke code, which is exactly the coupling the gateway exists to remove. |
| Anthropic Messages API or Google's format | Good APIs, but less widely supported by clients. They can be added later as *upstream* providers behind the same interface. |

### 8.3 Talking to providers: **official SDKs** behind our own interface

| Option | Verdict |
|---|---|
| **Official `openai` and `groq` SDKs** ✅ | Maintained by the providers, typed responses, correct streaming parsing, typed errors. The project brief names them. |
| Raw `httpx` calls | Full control and fewer dependencies, but we would reimplement SSE parsing, error typing and auth for each provider. Worth revisiting only if SDK overhead ever shows up in Phase 5 profiles. |
| LiteLLM | Already unifies 100+ providers, which is essentially this project as a library. Using it would hide the routing, error and streaming logic that **is** the engineering being demonstrated. It's also a large dependency whose failover semantics we would have to accept rather than design. |
| LangChain | Built for chains and agents, not low-latency proxying. Extra abstraction layers and overhead, and less control over streaming and errors. |

Whatever SDK we use, it's hidden behind `LLMProvider`. SDK types never leak past
`app/providers/`, so swapping an SDK, or adding Anthropic or Gemini, changes one file.

### 8.4 One adapter class for three providers

Because all three upstreams speak the same wire format, writing `OpenAIProvider`,
`GroqProvider` and `OllamaProvider` would have produced three near-identical classes. The
differences (§6) are small enough to handle with a constructor flag and tolerant parsing.
If a provider ever needs special behaviour, it can subclass `OpenAICompatibleProvider` and
override one method. A provider with a different wire format (e.g. Anthropic's native API)
would implement `LLMProvider` directly.

### 8.5 Groq: **`groq` SDK**, not the OpenAI SDK pointed at Groq

Groq also offers an OpenAI-compatible endpoint (`https://api.groq.com/openai/v1`), so the
OpenAI SDK alone would work. We use the official `groq` SDK because the project brief names it,
because it exposes Groq-specific fields like `x_groq.usage` in typed form, and because it shows
the adapter truly works across SDKs (its exceptions and HTTP stack differ, as the `httpx` vs
`httpx2` timeout issue showed). Cost: one more dependency. Switching back means changing one
constructor in `build_providers()`.

### 8.6 Local model: **Ollama** through its OpenAI-compatible endpoint

| Option | Verdict |
|---|---|
| **Ollama** ✅ | Easiest install on Windows, macOS and Linux. `ollama pull llama3.2` and it serves `/v1/chat/completions`. Runs on CPU or GPU. Has an official Docker image for Phase 5. |
| llama.cpp `llama-server` | Lighter and very fast, also OpenAI-compatible, but you manage GGUF files and build flags yourself. |
| vLLM | Best throughput (continuous batching, PagedAttention), but needs a CUDA GPU. Overkill for a dev laptop. The right choice for a production GPU box. |
| LM Studio | GUI-first, good for experimenting, hard to automate or containerize. |
| Hugging Face TGI | Production-grade, but heavier and GPU-oriented. |
| `transformers` loaded inside the gateway | Ties model inference to the API process. A slow generation would block the event loop or need its own thread pool, and a crash would take down the gateway. **Inference belongs in a separate process.** |

Since every option above except in-process `transformers` is OpenAI-compatible, moving from
Ollama to vLLM later only means setting `LOCAL_BASE_URL`. No code changes.

### 8.7 Streaming transport: **Server-Sent Events**

| Option | Verdict |
|---|---|
| **SSE** ✅ | One-way server→client stream over plain HTTP, which is exactly the shape of token streaming. It's what OpenAI, Anthropic and Groq use, so OpenAI clients parse it natively. Works through proxies and load balancers, and browsers have `EventSource`. |
| WebSockets | Two-way and stateful. More complex to load-balance, authenticate and scale. Useful for real-time voice, but no OpenAI client speaks it for chat completions. |
| Long polling | Higher latency and more requests. Feels choppy. |
| gRPC server streaming | Efficient, but needs HTTP/2 clients and generated stubs. Not browser-friendly and not compatible with OpenAI clients. |
| Chunked NDJSON | Simple, but not the format OpenAI clients expect. |

### 8.8 SSE implementation: FastAPI's `StreamingResponse`, not `sse-starlette`

`sse-starlette` adds keep-alive pings and disconnect helpers. We only need to write
`data: …\n\n` lines **byte-for-byte the way OpenAI does**, which a plain async generator in
`StreamingResponse` does with no extra dependency. Two headers make it proxy-safe:
`Cache-Control: no-cache` and `X-Accel-Buffering: no` (stops nginx-style buffering, which would
otherwise turn the stream into one delayed block).

### 8.9 Two error zones for streaming

This is the key streaming decision. HTTP sends the status line **once**, before the body.

- **Before the first token**, nothing has been sent. `open_stream()` deliberately waits for the
  first chunk, so a provider that is down, rate-limited or broken produces a real 502/429/504
  that clients and monitoring can see. The alternative, returning `200` immediately and
  reporting errors inside the stream, is simpler. But every failure would look like a success
  to load balancers and dashboards, and (crucially for Phase 2) it would rule out quietly
  switching providers.
- **After the first token**, the 200 is already sent. The gateway sends an SSE `error` event
  and ends **without** `[DONE]`, which makes the OpenAI SDK raise instead of silently
  returning a truncated answer. We do **not** splice in another provider's answer halfway
  through: two models' text joined mid-sentence would be incoherent.

The cost is that the response headers wait for the first token. That doesn't hurt perceived
latency, because the client can't show anything before the first token anyway.

### 8.10 Model naming: `provider/model`, plus aliases

We split on the **first `/`** rather than on `:` because Ollama tags use `:` (`llama3.2:3b`)
and some Groq model ids contain `/` (`meta-llama/llama-4-…`). The same convention is used by
OpenRouter and LiteLLM. Alternatives were a separate `provider` field (non-standard, so OpenAI
clients can't send it) or a header (invisible in request logs and awkward for SDK users).
**Aliases** (`fast`, `smart`, `local`) let operators change the model behind a name without
touching client code. That indirection is what Phase 2 turns into fallback chains.

### 8.11 Normalized errors, and why provider auth failures are 502

Callers never see SDK exceptions. `ProviderError.kind` drives both the HTTP status now and
retry decisions in Phase 2. A provider rejecting **our** API key becomes **502**, not 401:
the client's request was valid, and passing a 401 through would tell them to fix credentials
they don't control.

### 8.12 SDK retries turned off (`max_retries=0`)

Both SDKs retry twice by default. We turn that off so that **one** layer owns retries. With
SDK retries left on, Phase 2's retry-plus-fallback logic would multiply: 3 gateway attempts ×
3 SDK attempts = 9 calls to a struggling provider, with unpredictable latency. Phase 2 adds
retries centrally, where it can see the deadline and the fallback chain. The trade-off: in
Phase 1 alone, a single transient error reaches the client (configurable via
`provider_max_retries`).

### 8.13 Timeouts: connect 5 s, read 60 s

`REQUEST_TIMEOUT_S` is httpx's **read** timeout: the longest silence allowed between bytes.
For streaming that's the right measure. A total-request timeout would cut off long, healthy
generations, while a read timeout only fires when the provider goes quiet. It also bounds time
to the first token. Phase 2 adds a separate, shorter first-token deadline for failover.

### 8.14 Request-ID middleware as pure ASGI

Starlette's `BaseHTTPMiddleware` is easier to write, but it wraps the response body stream
and has a history of streaming and context-variable quirks. A 30-line pure ASGI middleware
only edits headers on `http.response.start`, so streamed bodies pass through untouched.
Request IDs matter now for log correlation. In Phase 3 they become the primary key of usage
log rows.

### 8.15 Token counts: provider-reported first, estimate as fallback

Providers' own counts are the billing truth, so we always prefer them. When they're missing
(some local servers), we estimate at about 4 characters per token and **flag it**
(`usage_estimated`), so later cost reports can tell exact counts from estimates. `tiktoken`
would be more accurate for OpenAI models but doesn't match Llama's tokenizer. Exact per-model
tokenization is a Phase 3 decision, made where cost actually gets calculated.

### 8.16 Config: `pydantic-settings` and environment variables

12-factor style: the same image runs anywhere, and secrets never live in the repo. That fits
Docker in Phase 5. Values are typed and validated at startup, so a malformed `ROUTE_ALIASES`
fails fast. A YAML routing file is a reasonable alternative once routes get complex (Phase 2
chains), and can be layered on top.

### 8.17 App factory and `app.state`, not globals

`create_app(settings, providers)` lets tests inject fakes without monkey-patching, and lets
Phase 3 add Redis and Postgres clients in one place. A full dependency-injection container
(e.g. `dependency-injector`) would be overkill at this size.

### 8.18 A mock provider instead of only HTTP mocking

Tools like `respx` or VCR cassettes mock HTTP for one SDK version and break when wire details
change. `MockProvider` implements the **interface** instead, so it works for unit tests, demos
without keys, Phase 2 failure injection (`mock/fail`, `mock/rate-limited`, `mock/slow`), and
Phase 5 load tests that measure the gateway's own overhead without paying for tokens. The SDK
adapter is still tested separately against its real exception classes.

### 8.19 No authentication yet

Phase 1 is meant to run on localhost. Real API keys need storage, hashing and per-key limits,
which is what Phase 3's PostgreSQL and Redis are for. Adding a temporary static-token check now
would just be thrown away. **Don't expose Phase 1 to the internet.**

---

## 9. How Phase 1 shapes the next phases

Phase 1 was built with specific seams so later phases add code instead of rewriting it.

### → Phase 2: Reliability & Fallback

| Phase 1 already provides | Phase 2 builds on it by |
|---|---|
| `ProviderError.kind` and `.retryable` (429, 5xx, timeout, connection → retryable; 400/401/404 → not) | Deciding from `kind`, never by matching error message text. Phase 2 separates *retry the same provider* (only when `retryable`) from *fall over to the next* (also on `auth` and `not_found`, since a misconfigured provider says nothing about the next one; never on `bad_request`, since an invalid request fails everywhere) |
| `ModelResolver.resolve()` returning one target from an alias | Changing alias values from `"groq/…"` to `["groq/…", "openai/…", "local/…"]` and returning an ordered chain |
| `open_stream()` waiting for the first chunk before committing to a 200 | Wrapping it in a loop: if the first chunk fails, move to the next provider. **The client never sees the failure.** After the first token, Phase 1's in-band error stays the right behaviour |
| SDK retries off (`max_retries=0`) | Adding exponential backoff with jitter in one place, inside a per-request deadline, with no multiplied attempts |
| Mock failure models (`mock/fail`, `mock/rate-limited`, `mock/slow`) | Proving "a failed primary routes to the backup with no user-facing error" in tests, with no real outage needed |
| Per-request log line with provider, latency and status | Adding which attempts failed and why, feeding a circuit breaker that skips a provider that keeps failing |

### → Phase 3: Guardrails, Usage & Cost

| Phase 1 already provides | Phase 3 builds on it by |
|---|---|
| `Usage` on every completion **and** stream (from the provider, or estimated and flagged) | Multiplying by a per-model price table to get the dollar cost of each request |
| `X-Request-ID` on every request | Using it as the usage-log row id, linking client logs, gateway logs and database rows |
| The end-of-stream `finally` block that already knows provider, model, usage and outcome (including `client_disconnected`) | Recording usage there, so cut-off streams are billed for what was actually generated |
| `create_app()` factory and `app.state` | Adding Redis and Postgres connections and an API-key dependency without touching providers |
| OpenAI error format (`429`, `type`, `code`) | Gateway rate limits return the same shape, so clients' existing 429 handling just works |

### → Phase 4: Semantic Caching & Workers

| Phase 1 already provides | Phase 4 builds on it by |
|---|---|
| A single entry point where the request is resolved before any provider is called | Checking the cache right after resolution. A hit skips the provider entirely |
| `ChatRequest.prompt_text()` / `ChatMessage.text()` | Getting the text to embed |
| A streaming path that emits OpenAI chunks from any `AsyncIterator[StreamChunk]` | Replaying a cached answer as a stream, so streaming clients get cache hits too |

### → Phase 5: Containers & Load Testing

| Phase 1 already provides | Phase 5 builds on it by |
|---|---|
| Env-var config, a stateless process, `LOCAL_BASE_URL` | Pointing at `http://ollama:11434/v1` inside docker-compose, with no code changes |
| `/health` | Using it for container health checks |
| `mock/echo-1` with configurable latency | Locust scenarios that measure the **gateway's** p95 and RPS without provider noise or cost |
| Time-to-first-token and total time already logged per stream | The metrics to tune against |

---

## 10. Known limitations of Phase 1

- **No failover or retries.** If the chosen provider is down, the request fails (with a clear
  error). Phase 2 fixes this.
- **No authentication or rate limiting.** Run it on localhost only (Phase 3).
- **Single choice only.** `n > 1`, tool and function calling, image inputs and `logprobs` are
  not forwarded.
- **Estimated usage is approximate** when a provider doesn't report usage. It's flagged in
  `x_gateway.usage_estimated`.
- **Mid-stream failures cannot be recovered**, by design (§8.9).
- **Prices aren't tracked yet**, so the gateway doesn't know dollar cost until Phase 3.
