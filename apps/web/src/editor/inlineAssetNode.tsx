import { Node, mergeAttributes } from "@tiptap/core";
import { Plugin, PluginKey } from "@tiptap/pm/state";
import { NodeViewWrapper, ReactNodeViewRenderer, type ReactNodeViewProps } from "@tiptap/react";
import React, { useState } from "react";

export type ChipStatus = "uploading" | "processing" | "ready" | "error";

export interface InlineAssetAttrs {
  clientId: string;
  assetId: string;
  label: string;
  fallbackText: string;
  thumbUrl: string;
  status: ChipStatus;
  errorMessage: string;
  ordinal: number;
  width: number;
  height: number;
  estTokens: number;
  bytes: number;
}

const InlineAssetChipView: React.FC<ReactNodeViewProps> = ({ node, selected, deleteNode }) => {
  const attrs = node.attrs as InlineAssetAttrs;
  const [hover, setHover] = useState(false);

  const ariaLabel = `Image ${attrs.ordinal || "?"}: ${attrs.label || attrs.assetId.slice(0, 8)}, status ${attrs.status}. Press Backspace to remove.`;

  return (
    <NodeViewWrapper
      as="span"
      className={`asset-chip asset-chip--${attrs.status} ${selected ? "asset-chip--selected" : ""}`}
      role="img"
      aria-label={ariaLabel}
      tabIndex={0}
      contentEditable={false}
      onMouseEnter={() => setHover(true)}
      onMouseLeave={() => setHover(false)}
      data-asset-id={attrs.assetId}
    >
      <span className="asset-chip__badge">#{attrs.ordinal || "?"}</span>
      {attrs.status === "ready" && attrs.thumbUrl ? (
        <img
          src={attrs.thumbUrl}
          alt={attrs.label || `Image ${attrs.ordinal}`}
          className="asset-chip__thumb"
        />
      ) : (
        <span className="asset-chip__spinner" aria-hidden="true">
          {attrs.status === "error" ? "!" : "…"}
        </span>
      )}
      <span className="asset-chip__label">{attrs.label || attrs.assetId.slice(0, 6)}</span>
      <button
        type="button"
        className="asset-chip__remove"
        aria-label={`Remove ${attrs.label || "image"}`}
        onClick={(e) => {
          e.preventDefault();
          e.stopPropagation();
          deleteNode();
        }}
      >
        ×
      </button>

      {hover && attrs.status === "ready" && attrs.thumbUrl && (
        <span className="asset-lightbox" role="tooltip">
          <img src={attrs.thumbUrl} alt="" className="asset-lightbox__img" />
          <span className="asset-lightbox__meta">
            {attrs.width}×{attrs.height} · ~{attrs.estTokens} tok ·{" "}
            {(attrs.bytes / 1024).toFixed(0)} KB
          </span>
        </span>
      )}
      {hover && attrs.status === "error" && attrs.errorMessage && (
        <span className="asset-lightbox asset-lightbox--error" role="tooltip">
          {attrs.errorMessage}
        </span>
      )}
    </NodeViewWrapper>
  );
};

export interface InlineAssetNodeOptions {
  validateAssetId?: (assetId: string) => boolean;
}

const adjacentSpacingKey = new PluginKey("inlineAssetAdjacentSpacing");

export const InlineAssetNode = Node.create<InlineAssetNodeOptions>({
  name: "inlineAsset",
  group: "inline",
  inline: true,
  atom: true,
  selectable: true,
  marks: "",

  addOptions() {
    return {
      validateAssetId: undefined,
    };
  },

  addAttributes() {
    return {
      clientId: { default: "" },
      assetId: { default: "" },
      label: { default: "" },
      fallbackText: { default: "this image" },
      thumbUrl: { default: "" },
      status: { default: "uploading" },
      errorMessage: { default: "" },
      ordinal: { default: 1 },
      width: { default: 0 },
      height: { default: 0 },
      estTokens: { default: 0 },
      bytes: { default: 0 },
    };
  },

  parseHTML() {
    return [
      {
        tag: "span[data-asset-id]",
        getAttrs: (el) => {
          if (!(el instanceof HTMLElement)) return false;
          const assetId = el.getAttribute("data-asset-id") || "";
          if (!assetId) return false;
          if (this.options.validateAssetId && !this.options.validateAssetId(assetId)) {
            return false;
          }
          return {
            assetId,
            label: el.getAttribute("data-label") || assetId.slice(0, 8),
            fallbackText: el.getAttribute("data-fallback-text") || "this image",
            status: "ready",
          };
        },
      },
    ];
  },

  renderHTML({ HTMLAttributes }) {
    return [
      "span",
      mergeAttributes(HTMLAttributes, {
        "data-asset-id": HTMLAttributes.assetId,
        "data-label": HTMLAttributes.label,
        "data-fallback-text": HTMLAttributes.fallbackText,
      }),
    ];
  },

  addNodeView() {
    return ReactNodeViewRenderer(InlineAssetChipView);
  },

  addProseMirrorPlugins() {
    const nodeType = this.type;
    return [
      new Plugin({
        key: adjacentSpacingKey,
        appendTransaction(transactions, _oldState, newState) {
          if (!transactions.some((tr) => tr.docChanged)) return null;

          const tr = newState.tr;
          let modified = false;
          let ordinal = 1;
          const insertions: Array<{ pos: number }> = [];

          newState.doc.descendants((node, pos, parent, index) => {
            if (node.type === nodeType) {
              if (node.attrs.ordinal !== ordinal) {
                tr.setNodeMarkup(pos, undefined, { ...node.attrs, ordinal });
                modified = true;
              }
              ordinal += 1;

              // Ensure an editable cursor slot between directly adjacent chips
              if (parent && index + 1 < parent.childCount) {
                const next = parent.child(index + 1);
                if (next.type === nodeType) {
                  insertions.push({ pos: pos + node.nodeSize });
                }
              }
            }
          });

          // Apply insertions from end to start so positions stay valid
          for (let i = insertions.length - 1; i >= 0; i -= 1) {
            tr.insertText(" ", insertions[i].pos);
            modified = true;
          }

          return modified ? tr : null;
        },
      }),
    ];
  },
});
