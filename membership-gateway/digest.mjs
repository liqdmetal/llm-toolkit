import { createHash, randomBytes } from 'node:crypto';

// Monero wallet RPC uses HTTP Digest when --rpc-login is enabled.
export function digestAuthorization(challenge, url, username, password) {
  if (!/^Digest\s/i.test(challenge || '')) throw new Error('Expected Digest authentication');
  const fields = {};
  const re = /([a-zA-Z0-9_-]+)=("(?:\\.|[^"])*"|[^,\s]+)/g;
  for (const match of challenge.slice(7).matchAll(re)) {
    fields[match[1].toLowerCase()] = match[2].startsWith('"')
      ? match[2].slice(1, -1).replace(/\\(.)/g, '$1') : match[2];
  }
  const algorithm = (fields.algorithm || 'MD5').toUpperCase();
  if (!['MD5', 'SHA-256'].includes(algorithm) || !fields.realm || !fields.nonce ||
      (fields.qop && !fields.qop.split(',').map(x => x.trim()).includes('auth')))
    throw new Error('Unsupported Digest challenge');
  const quote = value => {
    if (/[\r\n]/.test(value)) throw new Error('Invalid Digest field');
    return '"' + value.replace(/\\/g, '\\\\').replace(/"/g, '\\"') + '"';
  };
  const h = value => createHash(algorithm === 'MD5' ? 'md5' : 'sha256').update(value).digest('hex');
  const uri = new URL(url).pathname + new URL(url).search;
  const cnonce = randomBytes(16).toString('hex');
  const nc = '00000001';
  const ha1 = h(username + ':' + fields.realm + ':' + password);
  const ha2 = h('POST:' + uri);
  const response = fields.qop
    ? h([ha1, fields.nonce, nc, cnonce, 'auth', ha2].join(':'))
    : h([ha1, fields.nonce, ha2].join(':'));
  const parts = ['username=' + quote(username), 'realm=' + quote(fields.realm),
    'nonce=' + quote(fields.nonce), 'uri=' + quote(uri), 'response=' + quote(response),
    'algorithm=' + algorithm];
  if (fields.opaque) parts.push('opaque=' + quote(fields.opaque));
  if (fields.qop) parts.push('qop=auth', 'nc=' + nc, 'cnonce=' + quote(cnonce));
  return 'Digest ' + parts.join(', ');
}
