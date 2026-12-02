# Wiring a local lane into Lorca and Hermes

Both clients can talk to a vLLM lane, but they store the same five facts in
different shapes, and each has one trap that produces a confusing failure instead
of an error.

Hosts below are placeholders. Keys belong in the client's own store, never in this
repo.

## The five facts a lane needs

1. Base URL ending in `/v1` (OpenAI-compatible).
2. API key, if the server was started with `--api-key`.
3. The served model name, which must equal the server's `--served-model-name`.
4. The context window, which must be less than or equal to the server's
   `--max-model-len`.
5. Whether the model takes images.

## Lorca

Lorca reads `%USERPROFILE%\.lorca\credentials.json`. A custom lane lives under
`custom` with an id of the form `custom:<slug>`:

```json
"custom:q38": {
  "name": "5090 (27B Q6_K 262k nvfp4KV)",
  "api": "chat-completions",
  "base_url": "http://<5090-host>:8081/v1",
  "api_key": "<server key>",
  "models": [{"id": "q27b-int4", "context_window": 262144, "images": false}],
  "created_at": 0
}
```

Plus one line outside the entry, `changed_at["custom:q38"] = <epoch seconds>`.

Traps:

- `changed_at` is what tells Lorca the entry changed. Edit the models without
  bumping it and the old model list keeps being served.
- Lorca reads the file at serve start. Bounce the serve to pick up changes; the
  guard task brings it back if you only kill it.
- `context_window` above the server's `--max-model-len` does not fail at
  registration. It fails later, mid-chat, as a 400 from the server.
- `images: false` on a text-only lane keeps image attachments from being offered
  for a model that cannot read them.

Serve listens on its own port (4862 on this box) and takes a bearer token from
`~/.lorca/serve-token`. A scheduled task named `LorcaGuard` trims any chat whose
context exceeds 600k and restarts a serve that stops answering, which is why a
long-running chat can appear to lose its oldest turns.

## Hermes Agent

Hermes reads `%LOCALAPPDATA%\hermes\config.yaml`. A provider is a block under
`providers`, and an alias names it for `-m`:

```yaml
providers:
  q38:
    api: http://<5090-host>:8081/v1
    name: 5090 (27B Q6_K 262k nvfp4KV)
    default_model: q27b-int4
    context_length: 262144
    api_key: ${HERMES_PROVIDER_Q38_API_KEY}
    api_mode: chat_completions
model:
  aliases:
    local: {provider: q38, model: q27b-int4}
```

Set these with `hermes config set providers.q38.context_length 262144` rather than
editing YAML by hand; the command keeps the file valid and tells you where it
wrote.

Traps:

- `api_key` as `${VAR}` is expanded at load time. The variable must exist in the
  environment Hermes starts with, or the provider silently fails auth.
- `context_length` is used for budgeting before the request is sent. Set it lower
  than the server window if you want headroom for tool output.
- Alias entries take `provider` and `model`; a typo here produces "unknown model"
  rather than a fallback.

Verify a lane end to end with the alias, not the URL:

```
hermes -z "Reply with exactly: OK" -m 3090
```

## Reaching a lane that is not on this box

The 3090 is on a different machine and its serving port is not exposed. An SSH
tunnel maps it to loopback:

```
ssh -N -L 18082:127.0.0.1:8082 <user>@<3090-host>
```

Keep it alive with a scheduled task so both clients can use a `127.0.0.1` base URL
that never changes when the host address does. Point the client at
`http://127.0.0.1:18082/v1`, not at the host.

## Checking a lane before blaming the client

```
curl -s http://<base>/v1/models            # 200 and the served name
curl -s -X POST <base>/v1/chat/completions \
  -H 'Content-Type: application/json' -d '{"model":"<served name>","messages":[{"role":"user","content":"hi"}],"max_tokens":16}'
```

If the second call reports a 400 about context length, the client window is larger
than the server's. If it 404s on the model, `--served-model-name` and the client's
model id disagree. Both are config, not model, failures.
