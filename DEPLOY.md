# Deploying to GitHub Pages

This static Astro site is pre-configured with `.github/workflows/deploy.yml` (`withastro/action` + `actions/deploy-pages`) for `https://thisis-blake.github.io`.

## 3 Steps to Publish Live

1. **Create the public repository on GitHub:**
   Create a new empty repository named **`thisis-Blake.github.io`** under account **`thisis-Blake`** (do **not** initialize it with a README, license, or `.gitignore`).

2. **Add the remote and push `main`:**
   ```bash
   git remote add origin git@github.com:thisis-Blake/thisis-Blake.github.io.git
   git push -u origin main
   ```

3. **Enable GitHub Actions as the Pages source:**
   In GitHub, open **Settings → Pages → Build and deployment → Source** and select **GitHub Actions**. The deploy workflow will automatically build and publish the site to `https://thisis-blake.github.io` within ~1–2 minutes.

## Local Preview & Verification

```bash
npm run dev -- --host   # local development server
npm run build           # type-check + static production build -> dist/
npm run verify          # audit all HTML links, figures, OpenGraph tags, KaTeX, and RSS
```
