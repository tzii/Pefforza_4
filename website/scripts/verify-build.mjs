import assert from 'node:assert/strict';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { runInNewContext } from 'node:vm';

const directory = fileURLToPath(new URL('../dist/client/', import.meta.url));
const basePath = process.env.NEXT_PUBLIC_BASE_PATH ?? '/Pefforza_4';
const siteUrl =
  process.env.NEXT_PUBLIC_SITE_URL ?? 'https://tzii.github.io/Pefforza_4/';
const html = readFileSync(join(directory, 'index.html'), 'utf8');
const geometry = JSON.parse(
  readFileSync(new URL('../lib/geometry.json', import.meta.url), 'utf8'),
);
let assetCount = 0;

function verifyAsset(url) {
  if (/^(?:data:|#)/.test(url)) return;
  const resolved = new URL(url, siteUrl);
  assert.equal(
    resolved.origin,
    new URL(siteUrl).origin,
    `Unexpected external asset: ${url}`,
  );
  assert.ok(
    resolved.pathname.startsWith(`${basePath}/`),
    `Asset is missing the Pages prefix: ${url}`,
  );
  const relative = decodeURIComponent(
    resolved.pathname.slice(basePath.length + 1),
  );
  assert.ok(
    existsSync(join(directory, relative)),
    `Missing exported asset: ${url}`,
  );
  assetCount++;
}

for (const match of html.matchAll(
  /<(?:script|link|img)\b[^>]*\b(?:src|href)="([^"]+)"/g,
)) {
  verifyAsset(match[1]);
}
assert.ok(assetCount > 5, 'Expected scripts, styles, and public image assets');
assert.ok(
  html.includes(`rel="canonical" href="${siteUrl}"`),
  'Missing public canonical URL',
);

// The page is game-first: the intro, then the playable board, then the rest.
const order = [
  '<h1',
  'data-column="0"',
  `data-column="${geometry.cols - 1}"`,
  'id="how-it-works"',
  'id="get-started"',
  '<footer',
];
const positions = order.map((marker) => html.indexOf(marker));
positions.forEach((position, i) => {
  assert.notEqual(position, -1, `Missing page section: ${order[i]}`);
  assert.ok(
    i === 0 || position > positions[i - 1],
    `${order[i]} should come after ${order[i - 1]}`,
  );
});
for (const command of [
  'pip install -e .',
  'pefforza-gui --difficulty hard',
  'pefforza-cli --difficulty impossible',
  'pefforza-physical --difficulty impossible --watch',
])
  assert.ok(html.includes(command), `Missing command without JS: ${command}`);
assert.ok(html.includes('<noscript>'), 'Missing the no-JavaScript message');
assert.ok(
  html.includes('images/pefforza-hero.webp'),
  'Missing the product still',
);
assert.match(
  html,
  /href="https:\/\/tzii\.github\.io\/"[^>]*>Made by tzii</,
  'Missing the author credit',
);

const staticDirectory = join(directory, '_next', 'static');
const files = readdirSync(staticDirectory, { recursive: true });
for (const file of files.filter((name) => name.endsWith('.css'))) {
  const css = readFileSync(join(staticDirectory, file), 'utf8');
  for (const match of css.matchAll(/url\(["']?([^\s"')]+)["']?\)/g))
    verifyAsset(match[1]);
}
assert.ok(
  files.some(
    (name) =>
      name.endsWith('.css') &&
      readFileSync(join(staticDirectory, name), 'utf8').includes(
        'prefers-reduced-motion',
      ),
  ),
  'Missing reduced-motion styles',
);
const worker = files.find((name) => /game\.worker-.*\.js$/.test(name));
assert.ok(worker, 'Expected the independent AI Web Worker');
const bundles = files
  .filter((name) => name.endsWith('.js') && name !== worker)
  .map((name) => readFileSync(join(staticDirectory, name), 'utf8'))
  .join('\n');
assert.ok(
  bundles.includes(`${siteUrl}_next/static/${worker.replaceAll('\\', '/')}`),
  'Worker URL must use the Pages prefix',
);

assert.ok(
  !bundles.includes('ScrollTrigger'),
  'The page should scroll natively, without a scroll animation library',
);

const responses = [];
const workerScope = { postMessage: (message) => responses.push(message) };
runInNewContext(readFileSync(join(staticDirectory, worker), 'utf8'), {
  self: workerScope,
});
workerScope.onmessage({
  data: {
    board: Array(geometry.rows * geometry.cols).fill(geometry.empty),
    difficulty: 'hard',
  },
});
assert.equal(
  responses.length,
  1,
  'Compiled worker should answer a move request',
);
assert.equal(
  responses[0].column,
  Math.floor(geometry.cols / 2),
  'Hard should open in the center',
);
workerScope.onmessage({
  data: {
    board: Array(geometry.rows * geometry.cols).fill(geometry.empty),
    difficulty: 'impossible',
  },
});
assert.equal(
  responses.length,
  2,
  'Compiled worker should answer an impossible move request',
);
assert.equal(
  responses[1].column,
  Math.floor(geometry.cols / 2),
  'Impossible should open in the center from the opening book',
);
console.log(
  `Pages export verified: ${assetCount} asset references, canonical URL, game-first order, and compiled AI worker.`,
);
