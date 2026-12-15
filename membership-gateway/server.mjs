import { createGateway, openStore } from './gateway.mjs';

const env = process.env;
const db = openStore(env.MEMBERSHIP_DB || './membership.sqlite');
const server = createGateway({
  db, secret: env.BMC_WEBHOOK_SECRET, levelId: env.BMC_MEMBERSHIP_LEVEL_ID,
  minAmount: Number(env.BMC_MIN_AMOUNT), currency: env.BMC_CURRENCY,
  upstream: env.MODEL_BASE_URL, model: env.MODEL_NAME, upstreamKey: env.MODEL_API_KEY || ''
});
server.requestTimeout = 150000;
server.headersTimeout = 15000;
server.listen(Number(env.PORT || 8787), env.HOST || '127.0.0.1', () => {
  console.log('Membership gateway listening on', server.address());
});
for (const signal of ['SIGTERM', 'SIGINT']) {
  process.on(signal, () => server.close(() => { db.close(); process.exit(0); }));
}
