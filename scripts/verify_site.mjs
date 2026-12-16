#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';

const ROOT = process.cwd();
const DIST = path.join(ROOT, 'dist');
const SITE_ORIGIN = 'https://thisis-blake.github.io';

const errors = [];
const warnings = [];

function walk(dir, out = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      walk(full, out);
    } else {
      out.push(full);
    }
  }
  return out;
}

function resolveDistPath(urlPath) {
  const clean = decodeURIComponent(urlPath.split('#')[0].split('?')[0]);
  if (!clean.startsWith('/')) return null;
  const rel = clean.slice(1);
  if (rel === '') {
    const idx = path.join(DIST, 'index.html');
    return fs.existsSync(idx) ? idx : null;
  }
  const direct = path.join(DIST, rel);
  if (fs.existsSync(direct) && fs.statSync(direct).isFile()) {
    return direct;
  }
  const asIndex = path.join(DIST, rel, 'index.html');
  if (fs.existsSync(asIndex) && fs.statSync(asIndex).isFile()) {
    return asIndex;
  }
  return null;
}

function checkPngChunks(filePath) {
  const buf = fs.readFileSync(filePath);
  const sig = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  if (buf.length < 8 || !buf.subarray(0, 8).equals(sig)) {
    errors.push(`Invalid PNG header: ${path.relative(ROOT, filePath)}`);
    return;
  }
  const forbidden = new Set(['tEXt', 'zTXt', 'iTXt', 'eXIf', 'tIME']);
  let pos = 8;
  while (pos + 12 <= buf.length) {
    const len = buf.readUInt32BE(pos);
    const type = buf.subarray(pos + 4, pos + 8).toString('ascii');
    if (forbidden.has(type)) {
      errors.push(`Unstripped PNG metadata chunk (${type}) in ${path.relative(ROOT, filePath)}`);
    }
    pos += 12 + len;
  }
}

if (!fs.existsSync(DIST)) {
  console.error('ERROR: dist/ does not exist. Run `npm run build` first.');
  process.exit(1);
}

const allFiles = walk(DIST);
const htmlFiles = allFiles.filter((f) => f.endsWith('.html'));
const pngFiles = allFiles.filter((f) => f.endsWith('.png'));

// 1. Check required routes
const requiredRoutes = [
  '/',
  '/posts/',
  '/projects/',
  '/archive/',
  '/tags/',
  '/about/',
  '/rss.xml',
  '/sitemap-index.xml',
  '/404.html',
  '/posts/theseus-modular-moe-cartridges/',
  '/posts/routh-audit-gguf-quantization/',
  '/posts/gauge-symmetry-two-key-outlier-law/',
  '/posts/zero-byte-moe-router-recalibration-and-muon-quant/',
  '/posts/muon-quantization-flip/',
  '/posts/olmoe-cartridge-vs-lora/',
  '/posts/dow-revisited-dga-detection/',
  '/posts/mapping-the-baldwin-effect/',
  '/posts/local-coder-v2-harness/',
  '/posts/vestigial-fisherian-runaway/',
];

for (const route of requiredRoutes) {
  if (!resolveDistPath(route)) {
    errors.push(`Missing required route in dist/: ${route}`);
  }
}

// 2. Build ID index for fragment checks
const idsByFile = new Map();
for (const htmlFile of htmlFiles) {
  const html = fs.readFileSync(htmlFile, 'utf8');
  const ids = new Set();
  for (const m of html.matchAll(/\bid="([^"]+)"/g)) {
    ids.add(m[1]);
  }
  idsByFile.set(htmlFile, ids);
}

// 3. Audit every HTML page for links, images, OpenGraph images, and KaTeX errors
let checkedLinks = 0;
let checkedImages = 0;
let katexBlocks = 0;

for (const htmlFile of htmlFiles) {
  const relFile = path.relative(DIST, htmlFile);
  const html = fs.readFileSync(htmlFile, 'utf8');

  if (html.includes('katex-error')) {
    errors.push(`KaTeX parse error detected in ${relFile}`);
  }
  const katexMatches = html.match(/class="katex"/g);
  if (katexMatches) katexBlocks += katexMatches.length;

  // Check all hrefs
  for (const m of html.matchAll(/\bhref="([^"]+)"/g)) {
    const href = m[1];
    if (
      href.startsWith('http://') ||
      href.startsWith('https://') ||
      href.startsWith('mailto:') ||
      href.startsWith('javascript:')
    ) {
      continue;
    }
    if (href.startsWith('#')) {
      const frag = href.slice(1);
      if (frag && !idsByFile.get(htmlFile)?.has(frag)) {
        errors.push(`Broken same-page anchor ${href} in ${relFile}`);
      }
      checkedLinks += 1;
      continue;
    }
    if (href.startsWith('/')) {
      const target = resolveDistPath(href);
      if (!target) {
        errors.push(`Broken internal link ${href} in ${relFile}`);
      } else if (href.includes('#')) {
        const frag = href.split('#')[1];
        if (frag && target.endsWith('.html') && !idsByFile.get(target)?.has(frag)) {
          errors.push(`Broken cross-page anchor ${href} in ${relFile}`);
        }
      }
      checkedLinks += 1;
    }
  }

  // Check all <img src="..."> (ignore empty src="" on lightbox template element)
  for (const m of html.matchAll(/<img\b[^>]*\bsrc="([^"]*)"/g)) {
    const src = m[1];
    if (src === '') continue;
    if (src.startsWith('/')) {
      const target = resolveDistPath(src);
      if (!target) {
        errors.push(`Missing image ${src} referenced in ${relFile}`);
      } else if (fs.statSync(target).size === 0) {
        errors.push(`Zero-byte image ${src} referenced in ${relFile}`);
      }
      checkedImages += 1;
    } else if (!src.startsWith('http://') && !src.startsWith('https://') && !src.startsWith('data:')) {
      warnings.push(`Non-root image src "${src}" in ${relFile}`);
    }
  }

  // Check OG & Twitter image meta tags
  for (const m of html.matchAll(
    /<meta\s+(?:property="og:image"|name="twitter:image")\s+content="([^"]+)"/g
  )) {
    const imgUrl = m[1];
    if (imgUrl.startsWith(SITE_ORIGIN)) {
      const urlPath = imgUrl.slice(SITE_ORIGIN.length);
      if (!resolveDistPath(urlPath)) {
        errors.push(`Missing meta preview image ${urlPath} in ${relFile}`);
      }
    }
  }
}

// 4. Audit RSS feed
const rssPath = path.join(DIST, 'rss.xml');
if (fs.existsSync(rssPath)) {
  const rss = fs.readFileSync(rssPath, 'utf8');
  if (!rss.includes('<rss') || !rss.includes('</rss>')) {
    errors.push('rss.xml is missing <rss> root element');
  }
  const expectedPostSlugs = [
    'theseus-modular-moe-cartridges',
    'routh-audit-gguf-quantization',
    'gauge-symmetry-two-key-outlier-law',
    'zero-byte-moe-router-recalibration-and-muon-quant',
    'muon-quantization-flip',
    'olmoe-cartridge-vs-lora',
    'dow-revisited-dga-detection',
    'mapping-the-baldwin-effect',
    'local-coder-v2-harness',
    'vestigial-fisherian-runaway',
  ];
  for (const slug of expectedPostSlugs) {
    if (!rss.includes(`/posts/${slug}/`)) {
      errors.push(`rss.xml missing post link for /posts/${slug}/`);
    }
  }
}

// 5. Audit PNG metadata cleanliness in dist/
for (const png of pngFiles) {
  checkPngChunks(png);
}

console.log(`Site Verification Summary:`);
console.log(`  HTML pages audited : ${htmlFiles.length}`);
console.log(`  Internal links OK  : ${checkedLinks}`);
console.log(`  Image refs checked : ${checkedImages}`);
console.log(`  PNGs metadata-free : ${pngFiles.length}`);
console.log(`  KaTeX math nodes   : ${katexBlocks}`);

if (warnings.length > 0) {
  console.warn(`Warnings (${warnings.length}):`);
  for (const w of warnings) console.warn(`  - ${w}`);
}

if (errors.length > 0) {
  console.error(`FAILURES (${errors.length}):`);
  for (const e of errors) console.error(`  - ${e}`);
  process.exit(1);
}

console.log('ALL CHECKS PASSED (0 errors).');
