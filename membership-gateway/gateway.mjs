import { createServer } from 'node:http';
import { createHash, createHmac, randomBytes, timingSafeEqual } from 'node:crypto';
import { DatabaseSync } from 'node:sqlite';

const digest = value => createHash('sha256').update(value).digest('hex');
const truth = value => value === true || value === 'true';

export function openStore(path) {
  const db = new DatabaseSync(path);
  db.exec(`
    PRAGMA journal_mode = WAL;
    CREATE TABLE IF NOT EXISTS members (
      id TEXT PRIMARY KEY, active INTEGER NOT NULL, expires INTEGER NOT NULL,
      event_time INTEGER NOT NULL, priority INTEGER NOT NULL, key_hash TEXT UNIQUE
    );
    CREATE TABLE IF NOT EXISTS events (id TEXT PRIMARY KEY);
    CREATE TABLE IF NOT EXISTS xmr_invoices (
      id TEXT PRIMARY KEY, wallet_hash TEXT NOT NULL, account INTEGER NOT NULL,
      minor INTEGER NOT NULL, address TEXT NOT NULL, amount TEXT NOT NULL,
      created INTEGER NOT NULL, paid_at INTEGER
    );
  `);
  return db;
}

export function issueKey(db, id, now = Math.floor(Date.now() / 1000)) {
  const member = db.prepare('SELECT * FROM members WHERE id = ?').get(String(id));
  if (!member || !member.active || member.expires <= now) throw new Error('No active paid membership');
  const key = 'lm_' + randomBytes(32).toString('base64url');
  db.prepare('UPDATE members SET key_hash = ? WHERE id = ?').run(digest(key), String(id));
  return key;
}

function signatureValid(raw, secret, signature) {
  if (typeof signature !== 'string' || !/^[a-f0-9]{64}$/i.test(signature)) return false;
  const expected = createHmac('sha256', secret).update(raw).digest();
  return timingSafeEqual(expected, Buffer.from(signature, 'hex'));
}

export function applyMembershipEvent(db, event, levelId, { minAmount, currency }, now = Math.floor(Date.now() / 1000)) {
  if (event?.live_mode !== true) return 'ignored';
  if (!['membership.started', 'membership.updated', 'membership.cancelled', 'membership.paused'].includes(event.type)) return 'ignored';
  const d = event.data;
  if (!Number.isSafeInteger(event.event_id) || !Number.isSafeInteger(event.created) ||
      event.created <= 0 || event.created > now + 300 || !d || !Number.isSafeInteger(d.id)) return 'ignored';
  const sameLevel = String(d.membership_level_id) === String(levelId);
  const existing = db.prepare('SELECT id FROM members WHERE id = ?').get(String(d.id));
  if (!sameLevel && !existing) return 'ignored';
  const active = sameLevel && ['membership.started', 'membership.updated'].includes(event.type) &&
    d.status === 'active' && !truth(d.canceled) && !truth(d.paused) &&
    !truth(d.cancel_at_period_end) && Number.isSafeInteger(d.current_period_end) && d.current_period_end > now &&
    typeof d.amount === 'number' && d.amount >= minAmount &&
    typeof d.currency === 'string' && d.currency.toUpperCase() === currency.toUpperCase();
  // An equally timed cancellation wins over activation.
  const priority = active ? 0 : 1;
  const id = String(d.id);
  db.exec('BEGIN IMMEDIATE');
  try {
    if (db.prepare('SELECT id FROM events WHERE id = ?').get(String(event.event_id))) {
      db.exec('COMMIT');
      return 'duplicate';
    }
    db.prepare('INSERT INTO events(id) VALUES (?)').run(String(event.event_id));
    const old = db.prepare('SELECT event_time, priority FROM members WHERE id = ?').get(id);
    if (old && (old.event_time > event.created ||
        (old.event_time === event.created && old.priority >= priority))) {
      db.exec('COMMIT');
      return 'stale';
    }
    db.prepare(`INSERT INTO members(id, active, expires, event_time, priority)
      VALUES (?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET
      active=excluded.active, expires=excluded.expires, event_time=excluded.event_time,
      priority=excluded.priority, key_hash=CASE WHEN excluded.active=0 THEN NULL ELSE members.key_hash END`)
      .run(id, Number(active), Number.isSafeInteger(d.current_period_end) ? d.current_period_end : 0, event.created, priority);
    db.exec('COMMIT');
    return active ? 'active' : 'inactive';
  } catch (error) {
    db.exec('ROLLBACK');
    throw error;
  }
}

async function readBody(req, limit = 65536) {
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > limit) throw Object.assign(new Error('Request too large'), { status: 413 });
    chunks.push(chunk);
  }
  return Buffer.concat(chunks);
}

export function createGateway({ db, secret, levelId, minAmount, currency, upstream, model, upstreamKey = '', fetchImpl = fetch }) {
  const bmcEnabled = Boolean(secret);
  if (!upstream || !model || (bmcEnabled && (!/^\d+$/.test(String(levelId)) ||
      !Number.isFinite(minAmount) || minAmount <= 0 || !/^[A-Z]{3}$/.test(currency || ''))) ||
      (!bmcEnabled && (levelId || minAmount || currency))) throw new Error('Missing gateway configuration');
  const base = new URL(upstream);
  if (!['http:', 'https:'].includes(base.protocol) || base.username || base.password ||
      base.search || base.hash) throw new Error('Invalid upstream URL');
  const completionUrl = upstream.replace(/\/$/, '') + '/chat/completions';
  const limits = new Map();
  let busy = false;
  return createServer(async (req, res) => {
    const send = (status, data) => {
      res.writeHead(status, { 'content-type': 'application/json', 'cache-control': 'no-store' });
      res.end(JSON.stringify(data));
    };
    try {
      const path = new URL(req.url, 'http://localhost').pathname;
      if (req.method === 'GET' && path === '/health') return send(200, { status: 'gateway_running' });
      if (bmcEnabled && req.method === 'POST' && path === '/webhooks/bmc') {
        const raw = await readBody(req);
        if (!signatureValid(raw, secret, req.headers['x-signature-sha256'])) return send(401, { error: 'Invalid signature' });
        let event;
        try { event = JSON.parse(raw); } catch { return send(400, { error: 'Invalid JSON' }); }
        return send(200, { result: applyMembershipEvent(db, event, levelId, { minAmount, currency }) });
      }
      if (req.method !== 'POST' || path !== '/v1/chat/completions') return send(404, { error: 'Not found' });
      const match = /^Bearer (lm_[A-Za-z0-9_-]{43})$/.exec(req.headers.authorization || '');
      const member = match && db.prepare('SELECT id, expires FROM members WHERE key_hash = ? AND active = 1').get(digest(match[1]));
      const now = Math.floor(Date.now() / 1000);
      if (!member || member.expires <= now) return send(401, { error: 'Active membership required' });
      const raw = await readBody(req);
      let body;
      try { body = JSON.parse(raw); } catch { return send(400, { error: 'Invalid JSON' }); }
      if (!Array.isArray(body?.messages) || !body.messages.length || body.messages.length > 32 ||
          body.messages.some(m => !m || !['system', 'user', 'assistant'].includes(m.role) ||
            typeof m.content !== 'string' || m.content.length > 16000) ||
          (body.model !== undefined && body.model !== model) || body.stream ||
          (body.max_tokens !== undefined && (!Number.isInteger(body.max_tokens) || body.max_tokens < 1 || body.max_tokens > 1024)) ||
          (body.temperature !== undefined && (typeof body.temperature !== 'number' || body.temperature < 0 || body.temperature > 2))) {
        return send(400, { error: 'Invalid request or unsupported options' });
      }
      const minute = Math.floor(now / 60);
      for (const [id, item] of limits) if (item.minute !== minute) limits.delete(id);
      const count = limits.get(member.id)?.count || 0;
      if (count >= 12 || busy) return send(429, { error: 'Capacity limit reached, retry later' });
      limits.set(member.id, { minute, count: count + 1 });
      busy = true;
      try {
        const response = await fetchImpl(completionUrl, {
          method: 'POST', headers: { 'content-type': 'application/json', ...(upstreamKey ? { authorization: 'Bearer ' + upstreamKey } : {}) },
          body: JSON.stringify({ model, messages: body.messages.map(({ role, content }) => ({ role, content })), max_tokens: body.max_tokens ?? 256,
            ...(body.temperature === undefined ? {} : { temperature: body.temperature }), stream: false }),
          signal: AbortSignal.timeout(120000), redirect: 'error'
        });
        if (!response.ok) return send(502, { error: 'Model unavailable' });
        const result = await response.json();
        return send(200, result);
      } catch { return send(502, { error: 'Model unavailable' }); }
      finally { busy = false; }
    } catch (error) {
      if (!res.headersSent && !res.destroyed) send(error.status || 500, { error: error.status ? error.message : 'Internal error' });
    }
  });
}
