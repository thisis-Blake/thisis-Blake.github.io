import rss from '@astrojs/rss';
import type { APIContext } from 'astro';
import { getPublishedPosts } from '../lib/posts';

export async function GET(context: APIContext) {
  const posts = await getPublishedPosts();
  return rss({
    title: "thisis-Blake's Research Log",
    description:
      'Independent empirical ML engineering on consumer GPUs: llama.cpp quantization & MoE mechanics, evolutionary RL, and local multi-agent coding harnesses.',
    site: context.site ?? 'https://thisis-blake.github.io',
    items: posts.map((post) => ({
      title: post.data.title,
      pubDate: post.data.pubDate,
      description: post.data.abstract,
      link: `/posts/${post.id}/`,
      categories: [post.data.category, ...post.data.tags],
    })),
    customData: '<language>en-us</language>',
  });
}
