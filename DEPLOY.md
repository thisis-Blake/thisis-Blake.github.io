# Deploying to GitHub Pages

This static Astro site is pre-configured with `.github/workflows/deploy.yml` (`withastro/action` + `actions/deploy-pages`) for `https://thisis-blake.github.io`. A push to `main` on GitHub builds and publishes the site within ~1–2 minutes.

## Never push local `main` to GitHub

The GitHub repository is public: everything in a pushed commit can be read by anyone, including posts that the built site leaves out. Local `main` may hold unfinished posts, so publish from a branch that never held them.

Install the guard once per clone. It refuses a push to GitHub that contains a post without `draft: false`, or figures that no page uses:

```bash
install -m 0755 scripts/hooks/pre-push "$(git rev-parse --git-path hooks)/pre-push"
```

## Publishing

```bash
git fetch origin
git worktree add <folder> -b publish origin/main     # the first time only
cd <folder>
git merge --ff-only origin/main

# site code, then every post marked "draft: false"
git checkout main -- $(git ls-tree -r --name-only main | grep -v -e '^src/content/posts/' -e '^public/')
git checkout main -- $(git grep -lE '^draft: false' main -- src/content/posts | cut -d: -f2-)
git checkout main -- public/images/<post>            # only for a post that is new

npm ci && npm run build && npm run verify
git commit -m "Publish <what>"
git push origin publish:main
```

To publish a finished draft, set `draft: false` in it on `main` and add its address to the two lists in `scripts/verify_site.mjs` first.

## First-time setup

1. Create an empty public repository named **`thisis-Blake.github.io`** under the account **`thisis-Blake`** and add it: `git remote add origin git@github.com:thisis-Blake/thisis-Blake.github.io.git`
2. On GitHub, open **Settings → Pages → Build and deployment → Source** and select **GitHub Actions**.

## Local Preview & Verification

```bash
npm run dev             # local development server; it shows drafts, so keep it off the network
npm run build           # type-check + static production build -> dist/
npm run verify          # audit links, figures, OpenGraph tags, KaTeX, RSS, drafts and private strings
npm test                # tests for the guard and for the leak checks
```

`npm run verify` fails on `main` while it holds figures of unpublished posts, because Astro copies all of `public/` into the site. It has to pass on the `publish` branch.
