import type { Editor } from "@tiptap/core";
import type { PromptPart } from "../types";

/**
 * Walk the ProseMirror doc tree preserving explicit `\n\n` paragraph breaks
 * and emitting the layout-agnostic canonical PromptPart[] array.
 */
export function serializeEditorToParts(editor: Editor): {
  parts: PromptPart[];
  hasPendingUploads: boolean;
  hasErrors: boolean;
  imageCount: number;
  estTokens: number;
  totalBytes: number;
} {
  const rawParts: PromptPart[] = [];
  let hasPendingUploads = false;
  let hasErrors = false;
  let imageCount = 0;
  let estTokens = 0;
  let totalBytes = 0;

  const docJson = editor.getJSON();
  const blocks = docJson.content ?? [];

  blocks.forEach((block, blockIdx) => {
    if (blockIdx > 0) {
      rawParts.push({ type: "text", text: "\n\n" });
    }
    const children = block.content ?? [];
    for (const child of children) {
      if (child.type === "text" && typeof child.text === "string") {
        rawParts.push({ type: "text", text: child.text });
      } else if (child.type === "hardBreak") {
        rawParts.push({ type: "text", text: "\n" });
      } else if (child.type === "inlineAsset" && child.attrs) {
        const status = child.attrs.status as string;
        if (status === "uploading" || status === "processing") {
          hasPendingUploads = true;
        }
        if (status === "error") {
          hasErrors = true;
        }
        imageCount += 1;
        estTokens += Number(child.attrs.estTokens || 0);
        totalBytes += Number(child.attrs.bytes || 0);
        if (child.attrs.assetId) {
          rawParts.push({
            type: "asset",
            asset_id: String(child.attrs.assetId),
            modality: "image",
            fallback_text: String(child.attrs.fallbackText || "this image"),
            label: child.attrs.label ? String(child.attrs.label) : undefined,
          });
        }
      }
    }
  });

  // Merge consecutive text parts cleanly
  const merged: PromptPart[] = [];
  for (const part of rawParts) {
    if (part.type === "text") {
      if (merged.length > 0 && merged[merged.length - 1].type === "text") {
        (merged[merged.length - 1] as { type: "text"; text: string }).text += part.text;
      } else {
        merged.push({ ...part });
      }
    } else {
      merged.push(part);
    }
  }

  return { parts: merged, hasPendingUploads, hasErrors, imageCount, estTokens, totalBytes };
}
