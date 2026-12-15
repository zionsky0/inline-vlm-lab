import React from "react";
import ReactMarkdown from "react-markdown";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";

/**
 * Normalizes \(...\) and \[...\] delimiters to $...$ and $$...$$ so remark-math
 * parses all standard Gemini LaTeX outputs cleanly even mid-stream.
 */
function normalizeLatexDelimiters(src: string): string {
  return src
    .replace(/\\\[([\s\S]*?)\\\]/g, (_m, inner) => `\n$$${inner}$$\n`)
    .replace(/\\\(([\s\S]*?)\\\)/g, (_m, inner) => `$${inner}$`);
}

export const MathMarkdown: React.FC<{ content: string }> = React.memo(({ content }) => {
  const normalized = normalizeLatexDelimiters(content);
  return (
    <div className="math-md">
      <ReactMarkdown
        remarkPlugins={[remarkMath]}
        rehypePlugins={[[rehypeKatex, { throwOnError: false, strict: false }]]}
      >
        {normalized}
      </ReactMarkdown>
    </div>
  );
});
