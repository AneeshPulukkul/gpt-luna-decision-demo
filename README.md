# Luna Decision Triage

A small, end-to-end showcase for the **Azure OpenAI Decisions API** running on **`gpt-6-luna`**
in Microsoft Foundry. One request returns five typed decisions about a support ticket. Application
policy turns the probabilities into routing, an action plan, and a confidence gate that sends
uncertain tickets to a person.

This is the `gpt-6-luna` counterpart to the `Microsoft-Decision-1.1` demo. Same policy and UI, but
it talks to the OpenAI-style Decisions API instead of the Microsoft `systemone` endpoint.

The point is not to generate a reply. The point is to show what changes when a model returns a
`choice`, a `score`, and a `predicate` probability that code can branch on directly.

## What it demonstrates

- Five typed questions in a **single** API call.
- `predicate` (yes/no probability), `choice` (one of a fixed set), and `score` (ordered levels).
- Probabilities used as inputs to policy, not text parsed out of a completion.
- A confidence threshold that separates auto-routing from human review.
- Refusal handling: any question can return `type: "refusal"` and the ticket is sent to a person.
- A labeled scorecard for accuracy, severity error, p95 latency, refusal rate, and cost per decision.
- A React UI, a terminal demo, and the same Python client behind both.

## The API in one minute

- **Endpoint:** `POST https://<resource>.openai.azure.com/openai/v1/decisions`
- **Model:** `gpt-6-luna` is the only supported model today. The `model` field takes your
  **deployment name**, not the raw model name.
- **Auth:** `api-key` header or Microsoft Entra ID bearer token.
- **Request:** `{ "model", "input", "questions": [...] }`
- **Response:** `{ "model", "answers": [...], "usage": {...} }`, answers in question order.
- **Limits:** up to 400 questions, 128 images, 32 MB of images per request.
- **Pricing:** `$0.10` / 1M input tokens, `$0.01` / 1M cached input tokens, output not billed.

Question types and their answer fields:

| Type | Use it to | Main result |
| --- | --- | --- |
| `predicate` | Check whether a condition is true | `probability` (0–1) |
| `choice` | Select one option from a fixed set | `choice`, `probabilities[]`, `confidence` |
| `score` | Rate against ordered levels | `score`, `probabilities[]`, `confidence` |

```json
{
  "model": "gpt-6-luna",
  "input": "I was charged twice for my order. Please return the extra charge.",
  "questions": [
    { "type": "predicate", "name": "refund_requested",
      "instructions": "Does the customer ask for a refund?" }
  ]
}
```

```json
{
  "model": "gpt-6-luna",
  "answers": [
    { "type": "predicate", "name": "refund_requested", "probability": 0.95 }
  ],
  "usage": { "input_tokens": 162, "output_tokens": 0, "total_tokens": 162 }
}
```

## Layout

| Path | Purpose |
| --- | --- |
| `decision_client.py` | Decisions API client, URL normalization, retries, typed answer parsing, offline stub |
| `triage.py` | Question schema, thresholds, routing and action policy |
| `demo.py` | Terminal walkthrough |
| `scorecard.py` | Labeled evaluation harness |
| `selftest.py` | Offline checks for parsing, URL normalization, and policy |
| `app.py` | API server and built-UI host |
| `web/` | Vite + React UI |
| `samples.py` | Sample tickets |
| `config.py` | `.env` loading and client factory |

## Requirements

- Python 3.10+
- Node 20+ only if you build the UI

The Python API has **no third-party dependencies** when you use an API key. For Microsoft Entra ID
sign-in instead, install `azure-identity` and sign in with the Azure CLI.

## Quick start (offline)

No key, no deployment, no network calls:

```powershell
python selftest.py
python demo.py --mock
python app.py --mock
```

Open http://127.0.0.1:8000. Mock mode is a deterministic stub: it exercises the UI, policy, and
scorecard plumbing, not the hosted model.

## Use the real model

1. Deploy `gpt-6-luna` to an Azure OpenAI / Foundry resource in a region where it is available.
   The Decisions API is rolling out where `gpt-6-luna` is available; **East US 2 is excluded**.

   ```powershell
   az cognitiveservices account deployment create `
     --name <ACCOUNT_NAME> `
     --resource-group <RESOURCE_GROUP> `
     --deployment-name gpt-6-luna `
     --model-name gpt-6-luna `
     --model-format OpenAI `
     --model-version 2026-09-22 `
     --sku-name GlobalStandard `
     --sku-capacity 1
   ```

   Or deploy from the Foundry portal at https://ai.azure.com.

2. Configure and run. A `.env` is already included with placeholders; edit it, or copy
   `.env.example`:

   ```powershell
   # edit .env: AZURE_OPENAI_ENDPOINT, DEPLOYMENT_NAME, AZURE_OPENAI_API_KEY
   python selftest.py
   python demo.py "Checkout is down for all EU customers since 09:00."
   python scorecard.py
   python app.py
   ```

The client accepts these endpoint forms and resolves them to
`<endpoint>/openai/v1/decisions`:

- `https://your-resource.openai.azure.com/`
- `https://your-resource.openai.azure.com/openai/v1/`
- `https://your-resource.openai.azure.com/openai/v1/decisions`
- `https://your-resource.services.ai.azure.com/` (path appended the same way)

Environment variables override `.env`. The API key can also be supplied as `AZURE_API_KEY` or
`AZURE_AI_API_KEY`; the endpoint as `AZURE_ENDPOINT` or `FOUNDRY_ENDPOINT`.

### Raw request check

If a call fails, test the endpoint directly before blaming the demo. In Windows PowerShell:

```powershell
$body = @{
  model = "gpt-6-luna"
  input = "I was charged twice. Please refund the extra charge."
  questions = @(
    @{ type = "predicate"; name = "refund_requested"
       instructions = "Does the customer ask for a refund?" }
  )
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Method Post `
  -Uri "$env:AZURE_OPENAI_ENDPOINT/openai/v1/decisions" `
  -Headers @{ "api-key" = $env:AZURE_OPENAI_API_KEY } `
  -ContentType "application/json" `
  -Body $body
```

If `AZURE_OPENAI_ENDPOINT` already ends in `/openai/v1/`, do not append the path twice. If it
already ends in `/openai/v1/decisions`, use it as-is. The demo's client handles all of these forms.

## Web UI

Production (single process serves API and UI):

```powershell
cd web
npm install
npm run build
cd ..
python app.py
```

Development (Vite proxies `/api` to Python):

```powershell
# terminal 1
python app.py --api-only

# terminal 2
cd web
npm install
npm run dev
```

Open http://127.0.0.1:5173.

## Docker

```powershell
docker build -t luna-decision-triage .
docker run --rm -p 8000:8000 `
  -e AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/ `
  -e DEPLOYMENT_NAME=gpt-6-luna `
  -e AZURE_OPENAI_API_KEY=... `
  luna-decision-triage
```

On a PaaS, set `HOST=0.0.0.0` and let `PORT` come from the platform (the Dockerfile already sets
`HOST`).

To split frontend and backend across origins, build with `VITE_API_BASE=https://api.example.com`
and set `CORS_ORIGINS=https://app.example.com`. Same-origin deployment is simpler.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness, mock flag, deployment name, resolved endpoint |
| `GET` | `/api/config` | Deployment, samples, question schema, policy |
| `POST` | `/api/decide` | `{"text": "..."}` -> decisions, action plan, raw response |

Decision responses contain normalized answers plus the raw API payload. Input is capped at 8,000
characters and decisions are rate limited per IP (default 20/minute, `RATE_LIMIT_PER_MIN`, `0`
disables). The rate limiter is in-memory: put a gateway in front for multiple replicas.

## Policy

The model only returns probabilities. These thresholds live in `triage.py` and are visible in the UI.

| Rule | Default |
| --- | --- |
| Auto-route | team confidence >= 60% |
| Human review | team confidence < 60%, PII >= 50%, `abuse` category, or a refusal |
| P1 | severity >= 2.5, PII >= 50%, or `abuse` |
| Refund case | refund >= 65% and team `billing` |
| Churn alert | churn >= 65% |

Tune the thresholds against your own labeled tickets. The 16 examples in `scorecard.py` are
illustrative, not a benchmark.

## Luna vs Microsoft-Decision-1.1

| Dimension | gpt-6-luna Decisions API | Microsoft-Decision-1.1 |
| --- | --- | --- |
| Endpoint | `/openai/v1/decisions` | `/providers/microsoft/v1/systemone` |
| Auth | API key or Entra ID | API key or Entra ID |
| Input | Text and images | Text only |
| Question types | `predicate`, `choice`, `score` | `noul`, `choice`, `score` |
| Response | `answers[]` | `answers` map/list |
| Price (1M input) | $0.10 ($0.01 cached) | $0.042 |
| Output charge | None | None |

The policy layer is provider-agnostic. Swapping back to `Microsoft-Decision-1.1` is a client change,
not a UI or policy rewrite.

## Notes and limits

- Costs are estimates at `$0.10` per million input tokens (`LUNA_PRICE_PER_M_INPUT`) and `$0.01`
  per million cached input tokens (`LUNA_PRICE_PER_M_CACHED`); check current regional pricing.
- The model returns no rationale. Never present a probability as an explanation.
- A refusal is not a low-probability answer. Check `answer.type` before reading a result.
- The `redact_pii_before_storage` action is a signal, not a redaction implementation.
- Do not send real customer data to a public demo. Use mock mode for public instances or a
  dedicated, monitored deployment with a budget.
- The API also accepts images; this demo is text-only to keep the policy path clear.
- `gpt-6-luna` is the only model the Decisions API supports today.

## Sources

- [Use the Azure OpenAI Decisions API - Microsoft Foundry](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/decisions)
- [Decisions API reference - OpenAI](https://developers.openai.com/api/reference/resources/decisions)
- [Azure OpenAI Decisions API GA announcement](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/azure-openai-decisions-api-now-generally-available-in-microsoft-foundry/4567265)
- [gpt-6-luna model catalog](https://ai.azure.com/catalog/models/gpt-6-luna)
