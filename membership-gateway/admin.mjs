import { existsSync } from 'node:fs';
import { openStore, issueKey } from './gateway.mjs';

const path = process.env.MEMBERSHIP_DB || './membership.sqlite';
if (!existsSync(path)) throw new Error('Membership database does not exist');
const db = openStore(path);
try {
  const [command, id] = process.argv.slice(2);
  if (command === 'list') {
    console.log(db.prepare('SELECT id, active, expires, key_hash IS NOT NULL AS has_key FROM members').all());
  } else if (command === 'issue' && id) {
    console.log(issueKey(db, id));
  } else if (command === 'revoke' && id) {
    db.prepare('UPDATE members SET key_hash = NULL WHERE id = ?').run(id);
    console.log('Key revoked');
  } else {
    throw new Error('Usage: node admin.mjs list | issue <subscription-id> | revoke <subscription-id>');
  }
} finally { db.close(); }
