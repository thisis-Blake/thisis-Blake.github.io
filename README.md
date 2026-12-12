# thisis-Blake's Research Log

Static academic-minimalist research blog built with [Astro](https://astro.build/), ready for GitHub Pages at `https://thisis-blake.github.io`.

## Stack & Features

- **Pure static HTML output** via Astro 5 Content Collections (`@astrojs/rss`, `@astrojs/sitemap`).
- **Math & code:** `remark-math` + `rehype-katex` (bundled KaTeX CSS/fonts, zero external CDN dependencies) and dual-theme Shiki syntax highlighting.
- **Editorial reading experience:** Serif headings, `~70ch` measure, light paper-white default with a minimal light/dark toggle, auto-generated Table of Contents, scrollable academic tables, click-to-zoom full-resolution figures, OpenGraph/Twitter chart previews, and RSS syndication (`/rss.xml`).

## Commands

```bash
npm install
npm run dev -- --host   # local live preview
npm run build           # astro check + static build to dist/
npm run verify          # verify all internal links, images, KaTeX, OG tags, and RSS
```

See [DEPLOY.md](DEPLOY.md) for the 3-step GitHub Pages deployment instructions.
