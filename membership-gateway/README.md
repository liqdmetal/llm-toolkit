# LiQDMetal model membership gateway

Operator-managed prototype for paid access to a private OpenAI-compatible text model. Node 24 or newer is required. The service binds to loopback by default. No live wallet, subscription price, domain or model is configured by this project.

## What is implemented

- An authenticated, non-streaming `POST /v1/chat/completions` proxy with bounded prompts, output limits, per-key rate limits and one concurrent generation.
- Buy Me a Coffee membership webhook verification with HMAC, explicit tier and minimum amount/currency checks, duplicate and stale event handling, expiration and revocation. Test events never grant access.
- Optional Monero invoice administration using a private wallet RPC. Each invoice receives a new subaddress. Only unlocked, non-double-spent incoming transfers with at least 10 confirmations count. Access lasts 30 days from the first successful verification. This is a manual renewal and fulfillment workflow.
- Random bearer keys are stored only as hashes. An operator issues and delivers the key privately. Issuing again rotates the old key. No key is sent automatically.

## Local verification

Run `npm test` in this directory. Both payment paths use synthetic data in the tests. The model response is mocked. These tests do not prove a real payment, provider webhook, or GPU connection.

Copy `.env.example` to `.env` and configure the private model base URL and exact model name. Use a separate database for each deployment. Start with `node --env-file=.env server.mjs`. The default listener is `127.0.0.1:8787`. Set the database path to a protected persistent directory. The `/health` response only checks the gateway process.

## Buy Me a Coffee

Create a dedicated model-access membership level in the creator dashboard. Configure `BMC_WEBHOOK_SECRET`, `BMC_MEMBERSHIP_LEVEL_ID`, `BMC_MIN_AMOUNT` and `BMC_CURRENCY` together. Leave these unset for XMR-only operation. Set the webhook endpoint to the public HTTPS URL ending in `/webhooks/bmc` and subscribe to membership started, updated, cancelled and paused events. A dashboard test event is deliberately ignored for access.

After a genuine paid membership event, verify the subscription in the creator dashboard, then run `node --env-file=.env admin.mjs list` and `node --env-file=.env admin.mjs issue <subscription-id>`. Deliver the displayed key privately to the verified subscriber. Cancellation or pause revokes immediately, including cancellation scheduled at period end. The webhook does not independently verify bank settlement or refunds. Reconcile against the provider dashboard and revoke keys manually for refunds or missed events. Never use a general support tier unless its existing members are explicitly entitled to model access.

## Monero

Configure `XMR_WALLET_RPC` to a loopback wallet RPC or a secured local tunnel, `XMR_ACCOUNT` to the dedicated account and `XMR_PRICE_ATOMIC` to the approved membership price in atomic units. One XMR is 1,000,000,000,000 atomic units. Set `XMR_RPC_USERNAME` and `XMR_RPC_PASSWORD` through a secret manager if the wallet uses Digest authentication. The wallet must be synchronized and backed up. Never expose wallet RPC to the internet. Protect the local machine and tunnel, and use a dedicated wallet.

Run `node --env-file=.env xmr-admin.mjs create` to create an invoice. This creates a wallet subaddress and prints the invoice ID, amount and address. Share only the payment details with the buyer and record the invoice ID securely. After payment, run `node --env-file=.env xmr-admin.mjs check <id>`, then `node --env-file=.env xmr-admin.mjs issue <id>` to verify again and issue the key. No outgoing transaction is supported by this code.

Run `node --env-file=.env xmr-admin.mjs reconcile` periodically to recheck confirmations and revoke access after a reorganization. Schedule this as an operator-controlled service and alert on errors before selling. An invoice does not renew automatically. The first confirmed check starts the 30-day period.

## Before public launch

1. Confirm the actual model and provider license permit the intended hosted service. Set a price, usage terms, refund policy and support contact.
2. Confirm the GPU endpoint is private and test a harmless completion through the gateway. Configure HTTPS at a reverse proxy, request limits and access controls. Do not expose the raw model or wallet RPC.
3. Configure a dedicated payment account or membership tier. Complete a real payment and verify settlement, key delivery, access and cancellation or expiry. Synthetic tests do not replace this step.
4. Set up persistent storage, protected backups, monitoring, reconciliation and a secure key delivery process. The in-memory rate limiter resets on restart and is suitable for a single gateway process only.
5. Publish the membership offer only after the above checks pass. This prototype has no public checkout page or automatic key delivery.

## Client example

Send a bearer key to the gateway over HTTPS. The model name must match the configured name if supplied. Streaming and tool calls are not supported.

```json
{
  "messages": [{"role": "user", "content": "Reply with SERVICE_OK"}],
  "max_tokens": 32
}
```
