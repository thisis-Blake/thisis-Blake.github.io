import { defineConfig } from 'astro/config';
import sitemap from '@astrojs/sitemap';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { rehypeResearchEnhance } from './src/plugins/rehype-research-enhance.mjs';

/** @type {import('astro').AstroIntegration} */
const devServerFlag = {
  name: 'dev-server-flag',
  hooks: {
    'astro:config:setup': ({ command, updateConfig }) => {
      updateConfig({
        vite: {
          define: {
            // Strictly true only during `astro dev`; stays false in `astro build` even when
            // NODE_ENV=development (unlike Vite's `import.meta.env.DEV`).
            __ASTRO_DEV_SERVER__: JSON.stringify(command === 'dev'),
          },
        },
      });
    },
  },
};

export default defineConfig({
  site: 'https://thisis-blake.github.io',
  output: 'static',
  trailingSlash: 'always',
  integrations: [devServerFlag, sitemap()],
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [
      [rehypeKatex, { strict: false, trust: false }],
      rehypeResearchEnhance,
    ],
    shikiConfig: {
      themes: {
        light: 'github-light',
        dark: 'github-dark',
      },
      wrap: false,
    },
  },
});
