import { existsSync } from 'node:fs';
import { openStore, issueKey } from './gateway.mjs';
import { walletRpc, createInvoice, checkInvoice } from './xmr.mjs';

const path = process.env.MEMBERSHIP_DB || './membership.sqlite';
if (!existsSync(path)) throw new Error('Start the gateway to initialize its database first');
const db = openStore(path);
try {
  const [command, id] = process.argv.slice(2);
  if (command === 'issue' && id) {
    const rpc = walletRpc(process.env.XMR_WALLET_RPC);
    const status = await checkInvoice(db, rpc, id);
    if (!status.confirmed) throw new Error('Payment is not confirmed');
    console.log(issueKey(db, 'xmr:' + id));
  } else {
    const rpc = walletRpc(process.env.XMR_WALLET_RPC);
    if (command === 'create') {
      console.log(JSON.stringify(await createInvoice(db, rpc, process.env.XMR_PRICE_ATOMIC, Number(process.env.XMR_ACCOUNT || 0))));
    } else if (command === 'check' && id) {
      console.log(JSON.stringify(await checkInvoice(db, rpc, id)));
    } else if (command === 'reconcile') {
      for (const row of db.prepare('SELECT id FROM xmr_invoices').all()) {
        console.log(JSON.stringify(await checkInvoice(db, rpc, row.id)));
      }
    } else throw new Error('Usage: node xmr-admin.mjs create | check <id> | issue <id> | reconcile');
  }
} finally { db.close(); }
