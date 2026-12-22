// Tests for scripts/hooks/pre-push. Every push below is a real `git push` to a GitHub address,
// but ssh is replaced by a script that opens a scratch repo, so nothing leaves this machine.
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, test } from 'node:test';
import { fileURLToPath } from 'node:url';

const HOOK = path.join(path.dirname(fileURLToPath(import.meta.url)), 'pre-push');
const GITHUB = 'git@github.com:someone/someone.github.io.git';

let dir, repo, github, backup, env;

function git(...args) {
  return execFileSync('git', args, { cwd: repo, env, encoding: 'utf8', stdio: 'pipe' });
}

function push(...args) {
  const run = spawnSync('git', ['push', ...args], { cwd: repo, env, encoding: 'utf8' });
  return { ok: run.status === 0, text: run.stdout + run.stderr };
}

/** Write files (null deletes one) and commit them. */
function commit(files) {
  for (const [name, text] of Object.entries(files)) {
    const full = path.join(repo, name);
    if (text === null) {
      fs.rmSync(full);
    } else {
      fs.mkdirSync(path.dirname(full), { recursive: true });
      fs.writeFileSync(full, text);
    }
  }
  git('add', '-A');
  git('commit', '--quiet', '-m', 'change');
}

const post = (flag, body = 'Text.') => `---\ntitle: "A post"\n${flag}\n---\n${body}\n`;
const POSTS = 'src/content/posts';

beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pre-push-'));
  repo = path.join(dir, 'repo');
  github = path.join(dir, 'github.git');
  backup = path.join(dir, 'backup.git');
  const ssh = path.join(dir, 'ssh');
  fs.writeFileSync(
    ssh,
    `#!/bin/sh\nfor last; do :; done\ncase "$last" in\n  git-receive-pack* | git-upload-pack*) exec "\${last%% *}" '${github}' ;;\nesac\nexit 1\n`,
    { mode: 0o755 }
  );
  env = {
    PATH: process.env.PATH,
    HOME: dir,
    GIT_CONFIG_GLOBAL: '/dev/null',
    GIT_CONFIG_NOSYSTEM: '1',
    GIT_AUTHOR_NAME: 'Tester',
    GIT_AUTHOR_EMAIL: 'tester@example.invalid',
    GIT_COMMITTER_NAME: 'Tester',
    GIT_COMMITTER_EMAIL: 'tester@example.invalid',
    GIT_SSH_COMMAND: ssh,
    GIT_SSH_VARIANT: 'simple',
  };
  for (const bare of [github, backup]) {
    execFileSync('git', ['init', '--quiet', '--bare', '-b', 'main', bare], { env });
  }
  execFileSync('git', ['init', '--quiet', '-b', 'main', repo], { env });
  git('remote', 'add', 'origin', GITHUB);
  git('remote', 'add', 'backup', backup);
  // What is public already: one old post without any flag, from before the hook existed.
  commit({ 'README.md': '# Site\n', [`${POSTS}/old.md`]: post('featured: true') });
  assert.ok(push('origin', 'main').ok);
  fs.copyFileSync(HOOK, path.join(repo, '.git/hooks/pre-push'));
  fs.chmodSync(path.join(repo, '.git/hooks/pre-push'), 0o755);
});

afterEach(() => fs.rmSync(dir, { recursive: true, force: true }));

function assertRefused(result, words) {
  assert.equal(result.ok, false, `the push went through:\n${result.text}`);
  assert.match(result.text, words);
  assert.match(result.text, /nothing was sent/);
}

test('a draft on main is refused, and nothing reaches the public repo', () => {
  commit({ [`${POSTS}/secret.md`]: post('draft: true', 'unpublished result') });
  assertRefused(push('origin', 'main'), /secret\.md is in the commits/);
  assertRefused(push('--dry-run', 'origin', 'main'), /secret\.md is in the commits/);
  const there = execFileSync('git', ['-C', github, 'log', '--all', '--format=%s'], { env, encoding: 'utf8' });
  assert.equal(there.trim().split('\n').length, 1);
});

test('without the hook the same push goes through (the test setup is real)', () => {
  commit({ [`${POSTS}/secret.md`]: post('draft: true', 'unpublished result') });
  assert.ok(push('--no-verify', 'origin', 'main').ok);
  const text = execFileSync('git', ['-C', github, 'show', `main:${POSTS}/secret.md`], { env, encoding: 'utf8' });
  assert.match(text, /unpublished result/);
});

test('a draft that was deleted again is still in the history, so it is refused', () => {
  commit({ [`${POSTS}/secret.md`]: post('draft: true') });
  commit({ [`${POSTS}/secret.md`]: null });
  assertRefused(push('origin', 'main'), /secret\.md/);
});

test('a draft merged from another branch and dropped in the merge is refused', () => {
  git('checkout', '--quiet', '-b', 'side');
  commit({ [`${POSTS}/secret.md`]: post('draft: true') });
  git('checkout', '--quiet', 'main');
  commit({ 'src/pages/index.astro': 'x' });
  git('merge', '--quiet', '-s', 'ours', '-m', 'merge', 'side');
  assertRefused(push('origin', 'main'), /secret\.md/);
});

test('every way to get the flag wrong is refused', () => {
  const flags = ['drafts: true', 'Draft: true', 'status: draft', 'draft: "false"', 'featured: false', 'draft: yes'];
  for (const [i, flag] of flags.entries()) commit({ [`${POSTS}/p${i}.md`]: post(flag) });
  commit({ [`${POSTS}/none.md`]: 'no front matter at all\n', 'notes/idea.md': post('draft: true') });
  const result = push('origin', 'main');
  for (const name of [...flags.keys()].map((i) => `p${i}`).concat('none', 'notes/idea')) {
    assertRefused(result, new RegExp(`${name}\\.md`));
  }
  assert.doesNotMatch(result.text, /old\.md|README/);
});

test('a flag in the text of the post does not count', () => {
  commit({ [`${POSTS}/secret.md`]: post('draft: true', 'draft: false') });
  assertRefused(push('origin', 'main'), /secret\.md/);
});

test('a post is let through once it says draft: false, even if it began as a draft', () => {
  commit({ [`${POSTS}/new.md`]: post('draft: true') });
  commit({ [`${POSTS}/new.md`]: post('draft: false # ready') });
  const result = push('origin', 'main');
  assert.ok(result.ok, result.text);
});

test('site changes on a branch that never held a draft are let through', () => {
  commit({ [`${POSTS}/secret.md`]: post('draft: true') });
  git('checkout', '--quiet', '-b', 'publish', 'origin/main');
  commit({ 'src/pages/index.astro': 'x', 'DEPLOY.md': '# Deploy\n', 'public/robots.txt': 'x' });
  const result = push('origin', 'publish:main');
  assert.ok(result.ok, result.text);
});

test('figures that no page uses are refused, figures of a published post are not', () => {
  commit({ 'public/images/secret/fig.png': 'x' });
  assertRefused(push('origin', 'main'), /public\/images\/secret\/ is new/);
  commit({ [`${POSTS}/secret.md`]: post('draft: false', '![f](/images/secret/fig.png)') });
  const result = push('origin', 'main');
  assert.ok(result.ok, result.text);
});

test('new branches and tags on the public repo are checked too', () => {
  commit({ [`${POSTS}/secret.md`]: post('draft: true') });
  git('tag', '-a', 'v1', '-m', 'v1');
  assertRefused(push('origin', 'main:refs/heads/preview'), /secret\.md/);
  assertRefused(push('origin', 'v1'), /secret\.md/);
  assertRefused(push(GITHUB, 'main:refs/heads/preview'), /secret\.md/);
});

test('when the public repo has commits we do not have, the push is refused', () => {
  const other = path.join(dir, 'other');
  execFileSync('git', ['clone', '--quiet', github, other], { env, stdio: 'pipe' });
  execFileSync('git', ['-C', other, 'commit', '--quiet', '--allow-empty', '-m', 'elsewhere'], { env });
  execFileSync('git', ['-C', other, 'push', '--quiet', 'origin', 'main'], { env, stdio: 'pipe' });
  commit({ 'src/pages/index.astro': 'x' });
  assertRefused(push('--force', 'origin', 'main'), /git fetch origin/);
});

test('the backup on this machine still gets everything, and deleting a branch works', () => {
  commit({ [`${POSTS}/secret.md`]: post('draft: true') });
  assert.ok(push('backup', 'main').ok);
  assert.ok(push('--no-verify', 'origin', 'origin/main:refs/heads/temp').ok);
  assert.ok(push('origin', ':refs/heads/temp').ok);
});
