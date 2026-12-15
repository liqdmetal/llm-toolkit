import assert from 'node:assert/strict';
import { createHmac } from 'node:crypto';
import { once } from 'node:events';
import { applyMembershipEvent, createGateway, issueKey, openStore } from './gateway.mjs';

const db = openStore(':memory:');
const secret = 'test-secret';
const now = Math.floor(Date.now() / 1000);
let calls = 0;
const server = createGateway({
  db, secret, levelId: '42', minAmount: 10, currency: 'CAD', upstream: 'http://127.0.0.1:9999/v1', model: 'test-model',
  fetchImpl: async (url, options) => {
    calls++;
    assert.equal(url, 'http://127.0.0.1:9999/v1/chat/completions');
    assert.equal(JSON.parse(options.body).model, 'test-model');
    return Response.json({ choices: [{ message: { role: 'assistant', content: 'SERVICE_OK' } }] });
  }
});
server.listen(0, '127.0.0.1');
await once(server, 'listening');
const base = 'http://127.0.0.1:' + server.address().port;
const event = {
  event_id: 101, type: 'membership.started', live_mode: true, created: now,
  data: { id: 123, membership_level_id: 42, status: 'active', amount: 10, currency: 'CAD', current_period_end: now + 3600 }
};
async function webhook(payload, valid = true) {
  const raw = JSON.stringify(payload);
  const signature = valid ? createHmac('sha256', secret).update(raw).digest('hex') : '0'.repeat(64);
  return fetch(base + '/webhooks/bmc', { method: 'POST', headers: { 'x-signature-sha256': signature }, body: raw });
}
async function completion(key, extra = {}) {
  return fetch(base + '/v1/chat/completions', {
    method: 'POST', headers: { 'content-type': 'application/json', authorization: 'Bearer ' + key },
    body: JSON.stringify({ messages: [{ role: 'user', content: 'Say SERVICE_OK' }], ...extra })
  });
}
try {
  assert.equal((await webhook(event, false)).status, 401);
  assert.equal((await (await webhook({ ...event, live_mode: false })).json()).result, 'ignored');
  assert.equal((await (await webhook({ ...event, data: { ...event.data, membership_level_id: 99 } })).json()).result, 'ignored');
  assert.throws(() => issueKey(db, 123));
  assert.equal((await (await webhook(event)).json()).result, 'active');
  assert.equal((await (await webhook(event)).json()).result, 'duplicate');
  const key = issueKey(db, 123);
  const response = await completion(key);
  assert.equal(response.status, 200);
  assert.equal((await response.json()).choices[0].message.content, 'SERVICE_OK');
  assert.equal(calls, 1);
  assert.equal((await completion('invalid')).status, 401);
  assert.equal((await completion(key, { max_tokens: 99999 })).status, 400);
  const cancel = { ...event, event_id: 102, type: 'membership.cancelled', created: now + 1 };
  assert.equal((await (await webhook(cancel)).json()).result, 'inactive');
  assert.equal((await completion(key)).status, 401);
  assert.equal((await (await webhook({ ...event, event_id: 103 })).json()).result, 'stale');
  assert.throws(() => issueKey(db, 123));
  assert.equal(applyMembershipEvent(db, { ...event, event_id: 104, created: now + 2,
    data: { ...event.data, current_period_end: now - 1 } }, 42, { minAmount: 10, currency: 'CAD' }), 'inactive');
  console.log('PASS: signed webhook, test-event rejection, tier isolation, duplicate handling, key issuance, model proxy, limits, cancellation, stale events and expiry');
} finally {
  server.close();
  await once(server, 'close');
  db.close();
}
