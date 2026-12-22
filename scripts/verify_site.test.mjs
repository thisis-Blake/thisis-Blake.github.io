// Tests for scripts/verify_site.mjs: it runs on a small made-up dist/ in a scratch folder.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, test } from 'node:test';
import { fileURLToPath } from 'node:url';

const SCRIPT = path.join(path.dirname(fileURLToPath(import.meta.url)), 'verify_site.mjs');
const source = fs.readFileSync(SCRIPT, 'utf8');
const ROUTES = [...source.match(/requiredRoutes = \[([\s\S]*?)\];/)[1].matchAll(/'([^']+)'/g)].map((m) => m[1]);
const PNG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

let root;

function put(name, data) {
  const full = path.join(root, name);
  fs.mkdirSync(path.dirname(full), { recursive: true });
  fs.writeFileSync(full, data);
}

function verify() {
  const run = spawnSync(process.execPath, [SCRIPT], { cwd: root, encoding: 'utf8' });
  return { ok: run.status === 0, text: run.stdout + run.stderr };
}

beforeEach(() => {
  root = fs.mkdtempSync(path.join(os.tmpdir(), 'verify-site-'));
  const slugs = ROUTES.filter((r) => /^\/posts\/.+/.test(r));
  for (const route of ROUTES) {
    const page = route.endsWith('/') ? `dist${route}index.html` : `dist${route}`;
    put(page, '<html><img src="/images/used/fig.png"></html>');
  }
  put('dist/rss.xml', `<rss>${slugs.map((s) => `https://thisis-blake.github.io${s}`).join(' ')}</rss>`);
  put('dist/images/used/fig.png', PNG);
  fs.mkdirSync(path.join(root, 'src/content/posts'), { recursive: true });
});

afterEach(() => fs.rmSync(root, { recursive: true, force: true }));

test('a clean site passes', () => {
  const result = verify();
  assert.ok(result.ok, result.text);
});

test('private strings are found in any kind of text file', () => {
  // Put together here, so that this file holds no such string itself.
  const samples = [
    ['/ho', 'me/someone/notes'],
    ['/mn', 't/disk/runs'],
    ['192.168', '.1.20'],
    ['100.101', '.102.103'],
    ['host.tail1234.ts', '.net'],
    ['someone@exa', 'mple.com'],
    ['ghp', '_abcdefghijklmnop1234'],
    ['-----BEGIN OPENSSH PRIV', 'ATE KEY'],
  ].map((parts) => parts.join(''));
  for (const [i, text] of samples.entries()) {
    put('dist/about/index.html', `<html><p>${text}</p></html>`);
    assert.equal(verify().ok, false, `sample ${i} was not found in a page`);
    put('dist/about/index.html', '<html></html>');
    put('dist/_astro/app.js', `const x = "${text}";`);
    assert.equal(verify().ok, false, `sample ${i} was not found in a script`);
    put('dist/_astro/app.js', '');
  }
  assert.ok(verify().ok);
});

test('figures that no published page uses are found', () => {
  put('dist/images/unpublished/fig.png', PNG);
  const result = verify();
  assert.equal(result.ok, false);
  assert.match(result.text, /used by no published page.*images\/unpublished\/fig\.png/);
});

test('a post that is not on the list, and a draft page, are found', () => {
  put('dist/posts/surprise/index.html', '<html></html>');
  assert.match(verify().text, /not on the required list: surprise/);
  put('src/content/posts/surprise.md', '---\ntitle: "x"\ndraft: true\n---\n');
  assert.match(verify().text, /Draft post leaked into dist\/: \/posts\/surprise\//);
});

test('image types whose metadata is not checked are refused', () => {
  put('dist/images/used/photo.jpg', 'x');
  put('dist/about/index.html', '<html><img src="/images/used/photo.jpg"></html>');
  assert.match(verify().text, /does not cover: dist\/images\/used\/photo\.jpg/);
});
