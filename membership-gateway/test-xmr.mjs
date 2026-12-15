import assert from 'node:assert/strict';
import { openStore, issueKey } from './gateway.mjs';
import { walletRpc, createInvoice, checkInvoice } from './xmr.mjs';

const db = openStore(':memory:');
let transfers = [];
let wallet = 'test-wallet';
const rpc = async (method, params) => {
  if (method === 'get_address') return { address: wallet };
  if (method === 'create_address') return { address: 'test-subaddress', address_index: 7 };
  if (method === 'get_transfers') {
    assert.deepEqual(params.subaddr_indices, [7]);
    return { in: transfers };
  }
  throw new Error('Unexpected RPC');
};
try {
  assert.throws(() => walletRpc('http://example.com/json_rpc'));
  await assert.rejects(() => createInvoice(db, rpc, '0'));
  const invoice = await createInvoice(db, rpc, '50000000000');
  assert.equal((await checkInvoice(db, rpc, invoice.id)).confirmed, false);
  const transfer = { type: 'in', subaddr_index: { major: 0, minor: 7 }, double_spend_seen: false,
    locked: false, unlock_time: 0, confirmations: 10, amount: 50000000000 };
  transfers = [{ ...transfer, confirmations: 9 }, { ...transfer, locked: true }];
  assert.equal((await checkInvoice(db, rpc, invoice.id)).confirmed, false);
  transfers = [transfer];
  const result = await checkInvoice(db, rpc, invoice.id);
  assert.equal(result.confirmed, true);
  assert.match(issueKey(db, 'xmr:' + invoice.id), /^lm_/);
  assert.equal((await checkInvoice(db, rpc, invoice.id)).expires, result.expires);
  wallet = 'other-wallet';
  await assert.rejects(() => checkInvoice(db, rpc, invoice.id));
  wallet = 'test-wallet';
  transfers = [];
  assert.equal((await checkInvoice(db, rpc, invoice.id)).confirmed, false);
  assert.throws(() => issueKey(db, 'xmr:' + invoice.id));
  console.log('PASS: simulated XMR invoice, confirmation checks, key issuance, wallet isolation and revocation');
} finally { db.close(); }
