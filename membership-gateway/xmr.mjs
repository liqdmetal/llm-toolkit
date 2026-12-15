import { createHash, randomUUID } from 'node:crypto';
import { digestAuthorization } from './digest.mjs';

const hash = value => createHash('sha256').update(value).digest('hex');
const MONTH = 30 * 24 * 60 * 60;

// Wallet RPC must remain on a private loopback interface or a secured local tunnel.
export function walletRpc(endpoint, fetchImpl = fetch, { username = '', password = '' } = {}) {
  const url = new URL(endpoint);
  if (url.protocol !== 'http:' || !['127.0.0.1', '[::1]'].includes(url.hostname) ||
      url.pathname !== '/json_rpc' || url.username || url.password || url.search || url.hash)
    throw new Error('Wallet RPC must be a private loopback /json_rpc endpoint');
  if (Boolean(username) !== Boolean(password)) throw new Error('Both wallet RPC credentials are required');
  return async (method, params) => {
    if (!['get_address', 'create_address', 'get_transfers'].includes(method)) throw new Error('Unsupported wallet method');
    const options = {
      method: 'POST', headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ jsonrpc: '2.0', id: 'membership', method, params }),
      signal: AbortSignal.timeout(30000), redirect: 'error'
    };
    let res = await fetchImpl(url, options);
    if (res.status === 401 && username) {
      const authorization = digestAuthorization(res.headers.get('www-authenticate'), url, username, password);
      await res.body?.cancel();
      res = await fetchImpl(url, { ...options, headers: { ...options.headers, authorization } });
    }
    if (!res.ok) throw new Error('Wallet RPC failed');
    const data = await res.json();
    if (data.error || !data.result) throw new Error('Wallet RPC returned an error');
    return data.result;
  };
}

export function configuredWalletRpc(env = process.env) {
  return walletRpc(env.XMR_WALLET_RPC, fetch, {
    username: env.XMR_RPC_USERNAME || '', password: env.XMR_RPC_PASSWORD || ''
  });
}

async function walletHash(rpc, account) {
  const r = await rpc('get_address', { account_index: account, address_index: [0] });
  if (typeof r.address !== 'string' || !r.address) throw new Error('Missing wallet address');
  return hash(r.address);
}

export async function createInvoice(db, rpc, amount, account = 0) {
  if (!/^\d+$/.test(String(amount)) || BigInt(amount) <= 0n || BigInt(amount) > BigInt(Number.MAX_SAFE_INTEGER) ||
      !Number.isSafeInteger(account) || account < 0) throw new Error('Invalid amount or account');
  const wallet = await walletHash(rpc, account);
  const id = randomUUID();
  const r = await rpc('create_address', { account_index: account, label: 'llm-' + id });
  if (!Number.isSafeInteger(r.address_index) || r.address_index < 1 || typeof r.address !== 'string' || !r.address)
    throw new Error('Wallet did not return a subaddress');
  const created = Math.floor(Date.now() / 1000);
  db.prepare('INSERT INTO xmr_invoices(id,wallet_hash,account,minor,address,amount,created) VALUES (?,?,?,?,?,?,?)')
    .run(id, wallet, account, r.address_index, r.address, String(amount), created);
  return { id, address: r.address, amount_atomic: String(amount) };
}

export async function checkInvoice(db, rpc, id, now = Math.floor(Date.now() / 1000)) {
  const invoice = db.prepare('SELECT * FROM xmr_invoices WHERE id = ?').get(id);
  if (!invoice) throw new Error('Unknown invoice');
  if (await walletHash(rpc, invoice.account) !== invoice.wallet_hash) throw new Error('Wrong wallet');
  const result = await rpc('get_transfers', {
    in: true, account_index: invoice.account, subaddr_indices: [invoice.minor]
  });
  let received = 0n;
  for (const t of result.in || []) {
    if (t.type !== 'in' || t.subaddr_index?.major !== invoice.account || t.subaddr_index?.minor !== invoice.minor ||
        t.double_spend_seen !== false || t.locked !== false || t.unlock_time !== 0 ||
        !Number.isSafeInteger(t.confirmations) || t.confirmations < 10 ||
        !Number.isSafeInteger(t.amount) || t.amount <= 0) continue;
    received += BigInt(t.amount);
  }
  const paid = received >= BigInt(invoice.amount);
  const paidAt = invoice.paid_at ?? (paid ? now : null);
  const expires = paidAt === null ? 0 : paidAt + MONTH;
  db.exec('BEGIN IMMEDIATE');
  try {
    db.prepare('UPDATE xmr_invoices SET paid_at = ? WHERE id = ?').run(paidAt, id);
    if (paidAt !== null) {
      db.prepare(`INSERT INTO members(id,active,expires,event_time,priority) VALUES (?,?,?,?,?)
        ON CONFLICT(id) DO UPDATE SET active=excluded.active, expires=excluded.expires,
        key_hash=CASE WHEN excluded.active=0 THEN NULL ELSE members.key_hash END`)
        .run('xmr:' + id, Number(paid && expires > now), expires, now, 0);
    }
    db.exec('COMMIT');
  } catch (error) { db.exec('ROLLBACK'); throw error; }
  return { id, received_atomic: String(received), required_atomic: invoice.amount, confirmed: paid, expires };
}
