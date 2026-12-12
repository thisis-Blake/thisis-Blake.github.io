/**
 * Lightweight zero-dependency rehype plugin for academic research posts:
 * 1. Wraps <table> elements in <div class="table-wrap"> for clean horizontal scrolling.
 * 2. Promotes standalone <p><img ...></p> into semantic <figure class="research-figure">
 *    with click-to-zoom metadata and <figcaption> derived from alt text.
 */
export function rehypeResearchEnhance() {
  function transformNode(node) {
    if (!node || !Array.isArray(node.children)) return;

    const newChildren = [];
    for (const child of node.children) {
      transformNode(child);

      // Wrap tables in scrollable container (avoid double wrapping)
      if (child.type === 'element' && child.tagName === 'table') {
        newChildren.push({
          type: 'element',
          tagName: 'div',
          properties: { className: ['table-wrap'] },
          children: [child],
        });
        continue;
      }

      // Convert standalone paragraph containing only an image into <figure>
      if (child.type === 'element' && child.tagName === 'p' && Array.isArray(child.children)) {
        const meaningful = child.children.filter(
          (c) => !(c.type === 'text' && (!c.value || c.value.trim() === ''))
        );
        if (
          meaningful.length === 1 &&
          meaningful[0].type === 'element' &&
          meaningful[0].tagName === 'img'
        ) {
          const img = meaningful[0];
          const alt = typeof img.properties?.alt === 'string' ? img.properties.alt.trim() : '';
          img.properties = {
            ...img.properties,
            loading: 'lazy',
            decoding: 'async',
            'data-zoomable': 'true',
          };

          const figureChildren = [img];
          if (alt) {
            figureChildren.push({
              type: 'element',
              tagName: 'figcaption',
              properties: {},
              children: [{ type: 'text', value: alt }],
            });
          }

          newChildren.push({
            type: 'element',
            tagName: 'figure',
            properties: { className: ['research-figure'] },
            children: figureChildren,
          });
          continue;
        }
      }

      newChildren.push(child);
    }

    node.children = newChildren;
  }

  return (tree) => {
    transformNode(tree);
  };
}
