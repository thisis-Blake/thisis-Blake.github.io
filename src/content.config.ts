import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';

const posts = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/posts' }),
  schema: z.object({
    title: z.string(),
    subtitle: z.string().optional(),
    pubDate: z.coerce.date(),
    updatedDate: z.coerce.date().optional(),
    abstract: z.string(),
    verdict: z.string().optional(),
    tldr: z.array(z.string()).optional(),
    category: z.string(),
    tags: z.array(z.string()),
    heroImage: z.string(),
    heroAlt: z.string(),
    repoUrl: z.string().url().optional(),
    repoLabel: z.string().optional(),
    hardwareNote: z.string().optional(),
    featured: z.boolean().default(false),
    featuredOrder: z.number().optional(),
    // Required, and unknown keys are refused, so a forgotten or misspelled flag stops the build
    // instead of publishing the post.
    draft: z.boolean(),
  }).strict(),
});

export const collections = { posts };
