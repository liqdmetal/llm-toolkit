import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { once } from 'node:events';
import { createGateway, openStore, issueKey } from './gateway.mjs';
import { walletRpc, createInvoice, checkInvoice } from './xmr.mjs';

const db = openStore(':memory:');
const calls = [];
const fake = createServer(async (req, res) => {
  let raw = '';
  for await (const chunk of req) raw += chunk;
  const body = JSON.parse(raw);
  calls.push({ path: req.url, method: body.method });
  res.setHeader('content-type', 'application/json');
  if (req.url === '/json_rpc') {
    const result = body.method === 'get_address' ? { address: 'wallet-identity' } :
      body.method === 'create_address' ? { address: 'invoice-address', address_index: 3 } :
      body.method === 'get_transfers' ? { in: [{
        type: 'in', subaddr_index: { major: 0, minor: 3 }, double_spend_seen: false,
        locked: false, unlock_time: 0, confirmations: 12, amount: 50000000000
      }] } : null;
    return res.end(JSON.stringify({ jsonrpc: '2.0', id: body.id, result }));
  }
  assert.equal(req.url, '/v1/chat/completions');
  assert.equal(body.model, 'lab-model');
  res.end(JSON.stringify({ choices: [{ message: { role: 'assistant', content: 'SERVICE_OK' } }] }));
});
fake.listen(0, '127.0.0.1');
await once(fake, 'listening');
const upstream = 'http://127.0.0.1:' + fake.address().port;
const gateway = createGateway({ db, upstream: upstream + '/v1', model: 'lab-model' });
gateway.listen(0, '127.0.0.1');
await once(gateway, 'listening');
try {
  const rpc = walletRpc(upstream + '/json_rpc');
  const invoice = await createInvoice(db, rpc, '50000000000');
  assert.equal((await checkInvoice(db, rpc, invoice.id)).confirmed, true);
  const key = issueKey(db, 'xmr:' + invoice.id);
  const res = await fetch('http://127.0.0.1:' + gateway.address().port + '/v1/chat/completions', {
    method: 'POST', headers: { authorization: 'Bearer ' + key, 'content-type': 'application/json' },
    body: JSON.stringify({ messages: [{ role: 'user', content: 'Say SERVICE_OK' }] })
  });
  assert.equal(res.status, 200);
  assert.equal((await res.json()).choices[0].message.content, 'SERVICE_OK');
  assert.deepEqual(calls.map(c => c.method || c.path),
    ['get_address', 'create_address', 'get_address', 'get_transfers', '/v1/chat/completions']);
  console.log('PASS: HTTP wallet RPC to confirmed invoice to key to HTTP model completion (simulated services)');
} finally {
  gateway.close();
  fake.close();
  await Promise.all([once(gateway, 'close'), once(fake, 'close')]);
  db.close();
}
