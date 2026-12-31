# nucleusiq-openai-compatible

[![PyPI version](https://img.shields.io/pypi/v/nucleusiq-openai-compatible?color=brightgreen)](https://pypi.org/project/nucleusiq-openai-compatible/)
[![PyPI downloads](https://img.shields.io/pypi/dm/nucleusiq-openai-compatible?label=downloads%2Fmonth)](https://pypistats.org/packages/nucleusiq-openai-compatible)
[![Python versions](https://img.shields.io/pypi/pyversions/nucleusiq-openai-compatible)](https://pypi.org/project/nucleusiq-openai-compatible/)

**Generic OpenAI-compatible provider** for [NucleusIQ](https://github.com/nucleusbox/NucleusIQ): run agents against **any server that speaks the OpenAI Chat Completions protocol** — your own vLLM or SGLang deployment, llama.cpp, LM Studio, TGI, NVIDIA NIM, or an OpenAI-compatible cloud (OpenRouter, Together, Fireworks, DeepInfra, Databricks, LiteLLM, Azure OpenAI v1).

**Status:** **0.2.0** — **Development Status :: 5 - Production/Stable**. Requires **`nucleusiq>=0.7.13`**.

**Bring your own model. Bring your own key.** Nothing is inferred from a model name, and an unauthenticated local server is a first-class case, not a workaround.

```bash
pip install nucleusiq-openai-compatible
pip install 'nucleusiq-openai-compatible[tokenizer]'   # optional: exact token counts
pip install 'nucleusiq-openai-compatible[azure]'       # optional: Entra ID only
```

`pip install nucleusiq-openai-compatible` does **not** install Azure packages. `azure-identity` is an optional extra.

| Install | What is installed | Use for |
|---|---|---|
| `pip install nucleusiq-openai-compatible` | base package only | vLLM, SGLang, OpenRouter, Azure / Foundry **API key** |
| `pip install 'nucleusiq-openai-compatible[azure]'` | base + `azure-identity` | Azure / Foundry **Microsoft Entra ID** via `entra_token_provider()` |

Azure API-key auth needs no extra. Pass the key as `api_key=`. The `[azure]` extra is required only when you call `entra_token_provider()`. Without it, that helper raises `ImportError`.

`azure_auth.py` always ships with the package. Importing `nucleusiq_openai_compatible` does **not** import `azure.identity`. That import runs only inside `entra_token_provider()`. The `try/except` does not run on package import, vLLM, or Azure API-key use.

#### Base install, Azure API key

```bash
pip install nucleusiq-openai-compatible
```

```python
import os
from nucleusiq_openai_compatible import OpenAICompatibleLLM

llm = OpenAICompatibleLLM(
    base_url=os.environ["AZURE_OPENAI_ENDPOINT"],
    model=os.environ["AZURE_OPENAI_DEPLOYMENT"],  # deployment name
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    engine="azure",
)
```

This path does not need `[azure]` and does not raise `ImportError`.

#### Base install, Entra requested without the extra

```python
from nucleusiq_openai_compatible import entra_token_provider

entra_token_provider()
```

This is the only case that raises:

```text
ImportError: Microsoft Entra ID auth needs the azure extra. Install
nucleusiq-openai-compatible[azure] (azure-identity) ...
```

#### Extra installed, Entra ID

```bash
pip install 'nucleusiq-openai-compatible[azure]'
```

```python
import os
from nucleusiq_openai_compatible import OpenAICompatibleLLM, entra_token_provider

llm = OpenAICompatibleLLM(
    base_url=os.environ["AZURE_OPENAI_ENDPOINT"],
    model=os.environ["AZURE_OPENAI_DEPLOYMENT"],
    api_key=entra_token_provider(),
    engine="azure",
)
```

| What you want | Install | Calls `entra_token_provider()` | `ImportError` |
|---|---|---|---|
| No Azure packages | base package | no | no |
| Azure with API key | base package | no | no |
| Azure with Entra ID | `[azure]` extra | yes | only if the extra is missing |

---

## Quick start

```python
from nucleusiq_openai_compatible import OpenAICompatibleLLM

llm = OpenAICompatibleLLM(
    base_url="http://gpu-node-1:8000/v1",
    model="gemma-4-27b-it",       # your --served-model-name
    api_key="token-abc123",       # omit entirely if the server has no --api-key
    context_window=32_768,        # recommended: must match --max-model-len
    engine="vllm",
)
```

That is the whole configuration. Everything else has a safe default.

> **Pass `context_window` if you know it.** It must match the server's `--max-model-len`. Without it the provider reads `/v1/models` for `max_model_len`, and if that fails it falls back to a deliberately conservative **8192** with a warning. Over-reporting a window is the dangerous direction — the context engine would skip compaction and your server would reject the request.

### Dropping it into an agent

The LLM is a plain dependency; nothing else about your agent changes.

```python
import asyncio
from nucleusiq.agents import Agent
from nucleusiq.tools import CalculatorTool

agent = Agent(
    name="analyst",
    role="Data analyst",
    llm=llm,
    tools=[CalculatorTool()],
)

result = asyncio.run(agent.execute("What is 17% of 4,830?"))
print(result.output)
```

Tools, execution modes, memory, plugins, structured output and the context engine all behave exactly as they do on OpenAI or Anthropic. The context engine sizes its budget from `llm.get_context_window()`, so a 32K self-hosted model gets correct region-aware budgeting and progressive compaction rather than assumptions borrowed from a 128K cloud model.

### Check your deployment before running an agent

```python
report = await llm.validate()
print(report.render())
```

```
OpenAI-compatible endpoint validation: FAILED
  reachable          : True
  model found        : False
  context window     : 32768 (source: probe)
  served models      : gemma-4-27b-it, qwen3-32b
  error             : Model 'gemma-4' is not served by http://gpu-node-1:8000/v1.
                      This server serves: gemma-4-27b-it, qwen3-32b.
```

`validate()` is explicit and never called implicitly — a constructor should not perform I/O. Its value is that a wrong model name becomes a list of what the server *does* serve, instead of a bare `404` surfacing halfway through an agent run.

---

## One instance, one model

**An `OpenAICompatibleLLM` describes exactly one model on exactly one endpoint.** This is enforced: passing a different `model=` to `call()` raises.

The reason is structural. NucleusIQ reads `BaseLLM.get_context_window()` **once**, with no model argument, to size the entire context budget for a run. A per-call model switch would leave that budget sized for the wrong window — a silent context-overflow bug in the exact subsystem this framework exists to get right.

Serving several models from one node? Build several instances. They are cheap and share nothing but a URL.

```python
models = {
    "gemma":  OpenAICompatibleLLM(base_url=URL, model="gemma-4-27b-it", context_window=32_768, engine="vllm"),
    "qwen":   OpenAICompatibleLLM(base_url=URL, model="qwen3-32b",      context_window=40_960, engine="vllm"),
}
agent = Agent(name="a", role="r", llm=models["gemma"])
```

---

## Bring your own key

`api_key` covers almost every case, and accepts a **string or a callable**:

```python
api_key="token-abc123"                        # static
api_key=None                                  # unauthenticated local server (default)
api_key=lambda: vault.get("tenant-a-key")     # resolved per request
api_key=fetch_token_async                     # async callable also accepted
```

Callables are resolved **per request**, so key rotation and per-tenant credentials work with no agent rebuild. One instance can safely serve many tenants: credentials are applied through the SDK's `with_options()`, which returns a shallow copy sharing the connection pool and never mutates shared state.

For a server that wants the credential somewhere other than `Authorization: Bearer`, use a strategy:

| Strategy | Sends | Use for |
|---|---|---|
| `NoAuth()` *(default)* | nothing | local vLLM, SGLang, llama.cpp, LM Studio, Ollama |
| `BearerAuth(v)` | `Authorization: Bearer v` | vLLM `--api-key`, and every hosted OpenAI-compatible cloud |
| `HeaderAuth(name, v)` | `name: v` | Azure (`api-key`), gateways (`X-API-Key`) |

Azure OpenAI and Microsoft Foundry use the same Chat Completions path as the
OpenAI SDK. `api_key=` is enough: Foundry accepts the Azure API key as a
Bearer token. Bare portal hosts are rewritten to `/openai/v1`.
This API-key path works with the base install. It does **not** need
`nucleusiq-openai-compatible[azure]`.

```python
from nucleusiq_openai_compatible import OpenAICompatibleLLM

llm = OpenAICompatibleLLM(
    base_url="https://my-resource.services.ai.azure.com/openai/v1",
    model="gpt-oss-120b",          # deployment name, not the base model
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    engine="azure",
)
```

### Microsoft Entra ID

`azure_auth.py` is the Entra helper. It does not call Azure by itself.
`entra_token_provider()` builds the same token callable the OpenAI SDK
already accepts as `api_key=`. On every request, NucleusIQ asks that
callable for a fresh Microsoft Entra access token and sends it as
`Authorization: Bearer ...`.

The helper imports `azure.identity` only when it is called. A missing
extra does not break package import or Azure API-key auth. It raises
`ImportError` only if this Entra path is used without
`nucleusiq-openai-compatible[azure]`.

Use this path when you do not want to put an Azure API key in the app.
API-key auth above does not need this helper or the `[azure]` extra.

#### What you must configure

Do these steps in order. Skipping the role assignment is the usual cause
of `401` / `403`.

1. **Create the Azure resource and deploy a model.**
   Use an Azure OpenAI or Microsoft Foundry resource with a custom
   subdomain. Deploy the model you will call. `model=` is the
   **deployment name**, which can differ from the base model name.

2. **Copy the endpoint.**
   Use the OpenAI v1 URL:
   `https://YOUR-RESOURCE.openai.azure.com/openai/v1`
   or
   `https://YOUR-RESOURCE.services.ai.azure.com/openai/v1`.
   A bare portal host is rewritten to `/openai/v1`.

3. **Install the optional extra.**
   ```bash
   pip install 'nucleusiq-openai-compatible[azure]'
   ```
   This installs `azure-identity`. The base package does not.

4. **Choose the identity that will call the model.**

   | Where the code runs | Identity | What you configure |
   |---|---|---|
   | Local machine | Your user, after Azure CLI login | `az login` |
   | CI, server, or laptop without Azure CLI | Service principal | `AZURE_TENANT_ID`, `AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET` |
   | Azure VM / App Service / Container App | Managed identity | Enable the identity on that host |

   `entra_token_provider()` uses `DefaultAzureCredential`. That looks for
   environment credentials, then managed identity, then Azure CLI.
   A browser or Edge portal login is **not** enough. Sign in with
   `az login`, or set the service-principal variables.

5. **Assign a data-plane role to that same identity.**
   On the Azure OpenAI / Foundry resource, grant one of:
   - **Cognitive Services OpenAI User**
   - **Foundry User** (formerly Azure AI User)

   Assign the role to the identity from step 4. If you use a service
   principal, assign the role to the **app registration**, not only to
   your own user account. Role changes can take up to five minutes.

6. **Pass endpoint, deployment, and the token provider in code.**
   The provider does not read `AZURE_OPENAI_*` itself. You pass them:

   ```python
   import os
   from nucleusiq_openai_compatible import OpenAICompatibleLLM, entra_token_provider

   llm = OpenAICompatibleLLM(
       base_url=os.environ["AZURE_OPENAI_ENDPOINT"],
       model=os.environ["AZURE_OPENAI_DEPLOYMENT"],
       api_key=entra_token_provider(),
       engine="azure",
   )
   ```

   `api_key=` accepts this callable. NucleusIQ calls it per request.
   No API key is stored.

#### Local user login

```bash
az login
# if you belong to more than one tenant:
az login --tenant YOUR-TENANT-ID
```

Then run the Python snippet above. Your user account must have the role
from step 5.

#### Service principal

Create an app registration, create a client secret, then set:

```bash
AZURE_TENANT_ID=...
AZURE_CLIENT_ID=...
AZURE_CLIENT_SECRET=...
AZURE_OPENAI_ENDPOINT=https://YOUR-RESOURCE.services.ai.azure.com/openai/v1
AZURE_OPENAI_DEPLOYMENT=your-deployment-name
```

Assign **Cognitive Services OpenAI User** or **Foundry User** to that
app's service principal on the Foundry / Azure OpenAI resource. Then use
the same Python snippet. `DefaultAzureCredential` reads the three
`AZURE_*` identity variables automatically.

#### Common Entra failures

| Symptom | Cause | Fix |
|---|---|---|
| `ImportError` mentioning `[azure]` | extra not installed | `pip install 'nucleusiq-openai-compatible[azure]'` |
| `DefaultAzureCredential failed to retrieve a token` | no CLI login and no `AZURE_TENANT_ID` / `AZURE_CLIENT_ID` / `AZURE_CLIENT_SECRET` | `az login`, or set the service-principal variables |
| `401` / `403` / `PermissionDenied` | role missing, or assigned to the wrong identity | assign the role to the service principal or managed identity that is actually calling |
| Works in the portal, fails in Python | portal uses your browser session | Python uses `DefaultAzureCredential`, not Edge |
| `404` | wrong deployment name | pass the deployment name as `model=` |

`auth=HeaderAuth("api-key", ...)` still works for gateways that want the
classic Azure header.

This Azure path is Chat Completions. Hosted Foundry / Azure `web_search`
needs the Responses API, which this package does not call. Use the local
search tool instead:

```python
from nucleusiq.tools import WebSearchProvider, WebSearchTool

agent = Agent(
    ...,
    llm=llm,
    tools=[WebSearchTool(provider=WebSearchProvider.SERPAPI, max_results=3)],
)
```

`SERPAPI_API_KEY` must be set. The same tool works on vLLM and the other
Chat Completions engines.

`api_key="..."` is exactly sugar for `BearerAuth("...")`; passing both `api_key` and `auth` is rejected as ambiguous. Anything more exotic — mTLS, SigV4, a corporate proxy — goes through `http_client=` (bring your own configured `httpx.AsyncClient`) rather than a new strategy class.

**Secrets never leak.** Credentials are absent from `repr()`, logs, telemetry and mapped exception messages. Error text from the server is scrubbed before it is wrapped, because gateways routinely echo request headers into error bodies.

```python
>>> repr(llm)
"OpenAICompatibleLLM(base_url='http://gpu-node-1:8000/v1', model='gemma-4-27b-it', engine='vllm', context_window=32768, auth=<redacted>)"
```

---

## Thinking / reasoning models

Most current open-weight models can think before answering, and getting this wrong is quiet rather than loud. Two things to set:

```python
llm = OpenAICompatibleLLM(
    base_url=URL,
    model="qwen3-32b",
    engine="vllm",
    context_window=40_960,
    is_reasoning_model=True,                            # 1. budget
    chat_template_kwargs={"enable_thinking": True},     # 2. switch
)
```

**1. `is_reasoning_model=True` is load-bearing, not cosmetic.** Thinking and visible output share one completion budget, and the framework widens the budget for internal calls (Critic, Refiner, Decomposer) when this is set. Left `False` on a thinking model, those calls get truncated mid-thought and come back unusable. It is never inferred from the model name — a served name is arbitrary on a self-hosted deployment. If a response arrives with separated thinking while this is `False`, you get a one-time warning telling you to set it.

**2. The thinking switch differs per model family**, and the default differs too:

| Family | Default | Toggle |
|---|---|---|
| Qwen3 series | **on** | `{"enable_thinking": False}` to disable |
| **Gemma 4** | **off** | `{"enable_thinking": True}` to enable |
| IBM Granite 3.2 | off | `{"thinking": True}` |
| DeepSeek-V3.1 | off | `{"thinking": True}` |

`chat_template_kwargs` is set once on the constructor and forwarded on every request, because the chat template is applied server-side per request. You can also set it server-wide with vLLM's `--default-chat-template-kwargs`.

Your server needs `--reasoning-parser` for thinking to arrive in its own field:

```bash
vllm serve google/gemma-4-27b-it \
  --served-model-name gemma-4-27b-it \
  --max-model-len 32768 \
  --reasoning-parser gemma4 \
  --enable-auto-tool-choice --tool-call-parser hermes
```

Without a reasoning parser, thinking text arrives inline in `content` — and `validate()` warns you about that combination.

Reading it back:

```python
response = await llm.call(messages=[...])
response.content            # the answer
response.reasoning          # the thinking, separated
response.reasoning_tokens   # thinking tokens, when the server reports them
```

The provider reads **both** `reasoning` and the older `reasoning_content` field name, since vLLM renamed it and both are still in the wild depending on server version.

On engines that support it (vLLM, SGLang, OpenRouter, LiteLLM, Azure), `reasoning_effort` is forwarded rather than stripped — vLLM maps it onto the template's thinking switch. On engines that don't, it is dropped silently rather than triggering a `400`.

### When thinking arrives but the answer doesn't

There is a known vLLM failure mode where the chat template and the `--reasoning-parser` disagree, and the **entire answer comes back as reasoning with `content: null`** ([vLLM #53284](https://github.com/vllm-project/vllm/issues/53284)). The provider detects this and tells you what to do instead of reporting an empty completion:

```python
if response.reasoning_only:
    ...   # a warning is already logged with the remediation
```

The fix is nearly always to pass the thinking toggle explicitly rather than relying on the template default.

---

## Tool calling

Tools work unchanged — pass them to `Agent(tools=[...])`. Every tool is a **local function tool**: a self-hosted inference server has no server-side tool runtime, so `NATIVE_TOOL_TYPES` is empty and every `ToolCallRecord` is `executed_by="local"`.

Your vLLM or SGLang server must be started for it:

```bash
--enable-auto-tool-choice --tool-call-parser hermes
```

Parser choice depends on the model family — `hermes`, `llama3_json`, `mistral`, `granite`, `qwen3_coder`, `deepseek_v3`, `glm45`. If your server was started without those flags, pass `supports_tools=False` and the provider will warn and drop tools rather than let the server reject the request.

Fragmented tool-call deltas in streams are merged automatically: servers send `id` and `name` in the first fragment and `arguments` across many, and the accumulator reassembles whole calls.

Note that **not every thinking model supports tools** — DeepSeek-R1 does not, while QwQ-32B and Qwen3 do. Check your model's parser row in the vLLM reasoning docs.

### Structured output plus tools — the one real trap

vLLM applies constrained decoding for `response_format`. Send **both** `tools` and `response_format` with `tool_choice="auto"` and the grammar forces JSON, so the model **never emits tool calls** — you get `tool_calls: []` and a JSON body ([vLLM #39929](https://github.com/vllm-project/vllm/issues/39929)). OpenAI's cloud does not behave this way. For an agent framework this is severe: enabling structured output would silently disable the tool loop.

The provider will not let that happen. `structured_output_with_tools` controls how it is resolved:

| Mode | Behavior |
|---|---|
| `"prompt"` *(default)* | Omit `response_format`, inject the schema into the system message, validate the reply. **Tools keep working and you still get structured output.** |
| `"drop"` | Omit `response_format` and warn. |
| `"error"` | Raise before the HTTP call. |

With no tools present, native `response_format={"type": "json_schema"}` is used normally — or `json_object` plus a prompt-injected schema on servers without schema support.

---

## Engine presets

`engine=` sets capability defaults. Every field stays overridable, because what a server can actually do depends on the flags it was started with. A typo lists the valid names.

| Preset | Auth | Tools | JSON schema | Thinking |
|---|---|---|---|---|
| `vllm` | none / Bearer | needs `--tool-call-parser` | yes | needs `--reasoning-parser` |
| `sglang` | none / Bearer | needs `--tool-call-parser` | yes | yes |
| `tgi` | Bearer | yes | partial | no |
| `llamacpp` | none / Bearer | build-dependent | `json_object` | build-dependent |
| `lmstudio` | none | yes | yes | yes |
| `ollama` | none / Bearer | yes | yes | yes |
| `nim` | Bearer | yes | yes | yes |
| `openrouter` | Bearer | yes | model-dependent | yes |
| `together`, `fireworks`, `deepinfra` | Bearer | yes | model-dependent | varies |
| `databricks`, `litellm` | Bearer | yes | yes | varies |
| `azure` | `api-key` or Bearer | yes | yes | yes |
| `generic` | none | conservative | off | no |

Overriding when your server differs from the preset:

```python
llm = OpenAICompatibleLLM(
    base_url=URL, model="my-model", engine="vllm", context_window=8_192,
    supports_tools=False,             # started without --enable-auto-tool-choice
    supports_json_schema=False,
    strict_capabilities=True,         # raise instead of warn on unsupported combos
)
```

---

## Sampling and engine-specific knobs

```python
from nucleusiq_openai_compatible import OpenAICompatibleLLMParams

llm = OpenAICompatibleLLM(
    base_url=URL, model="gemma-4-27b-it", engine="vllm", context_window=32_768,
    llm_params=OpenAICompatibleLLMParams(
        temperature=0.2,
        seed=42,
        parallel_tool_calls=True,
        extra_body={                         # engine-specific escape hatch
            "top_k": 40,
            "repetition_penalty": 1.05,
        },
    ),
)
```

`extra_body` is the escape hatch for anything outside the OpenAI schema — `top_k`, `min_p`, `repetition_penalty`, `guided_json`, `guided_regex`, `guided_choice`, `chat_template_kwargs`. It is forwarded only on engines that tolerate a non-standard body.

OpenAI-cloud-only parameters (`service_tier`, `store`, `prompt_cache_key`, `logit_bias`, `logprobs`, `modalities`, `audio`, …) are **stripped before the request**, logged at debug. Strict servers answer `400 unknown parameter` rather than ignoring them, and these routinely arrive from a shared `AgentConfig` written for OpenAI.

---

## Token counting

By default tokens are estimated at ~4 characters per token, matching the framework default. That is approximate, and worst on code and non-English text — exactly where a context budget matters. For exact counts, declare the model's own tokenizer:

```python
llm = OpenAICompatibleLLM(
    base_url=URL, model="gemma-4-27b-it", context_window=32_768,
    tokenizer="google/gemma-4-27b-it",     # needs the [tokenizer] extra
)
```

`tiktoken` is deliberately **not** used: it is an OpenAI tokenizer family and would produce systematically wrong counts for Llama, Qwen, Gemma or Mistral. Which method is in use is recorded on every call record, so telemetry can tell measured counts from estimated ones.

---

## Errors

Provider errors map onto the standard `nucleusiq.llms.errors` hierarchy, so error handling is identical across providers. Self-hosted specifics:

- **Connection errors are expected** — GPU nodes restart and models take minutes to load. These retry with exponential backoff, and a "model is still loading" 503 is treated as retryable.
- **Context overflow is recognized from vLLM and TGI phrasing**, not just OpenAI's, so it surfaces as `ContextLengthError` and the context engine can compact rather than fail the run. If you see this unexpectedly, your `context_window` is probably larger than the server's `--max-model-len`.
- **`401` is never retried** — it is a caller problem, and the message names the auth strategy without ever printing the value.

```python
from nucleusiq.llms.errors import ContextLengthError, ProviderConnectionError

try:
    result = await agent.execute(task)
except ProviderConnectionError:
    ...   # node down or base_url wrong
except ContextLengthError:
    ...   # window larger than the server's real limit
```

---

## Introspection

```python
caps = llm.capabilities            # frozen, read-only
caps.context_window                # 32768
caps.context_window_source         # "explicit" | "probe" | "engine" | "default"
caps.supports_tools                # True
caps.is_reasoning_model            # True
caps.token_count_method            # "tokenizer" | "heuristic"
```

`context_window_source` answers the most common self-hosted question: *where did that number come from?*

---

## Which provider should I use?

| Situation | Package |
|---|---|
| OpenAI cloud (Responses API, hosted tools, `reasoning_effort`) | `nucleusiq-openai` |
| Anthropic, Gemini, Groq | `nucleusiq-anthropic`, `nucleusiq-gemini`, `nucleusiq-groq` |
| Local Ollama, native API | `nucleusiq-ollama` |
| **Your own vLLM / SGLang / TGI / llama.cpp / LM Studio** | **this package** |
| **An OpenAI-compatible cloud with no first-party NucleusIQ provider** | **this package** |

This package deliberately does not depend on `nucleusiq-openai`: it carries no Responses API code and no `tiktoken`, and the two evolve independently.

---

## Not yet supported

Planned after `0.2.0`: `/v1/embeddings`, vision content parts, and engine auto-detection from `/v1/models`. Guided decoding as a first-class structured-output mode (`guided_json`) is under consideration. Hosted Azure / Foundry Responses API tools are also out of this package.

## See also

- [Root README](https://github.com/nucleusbox/NucleusIQ)
- [Changelog](https://github.com/nucleusbox/NucleusIQ/blob/main/CHANGELOG.md)
- [`examples/`](examples/README.md) — runnable scripts (not shipped in the wheel)

## License

MIT — see the repository root.
