export type LayoutMode = "interleaved" | "batched_prefix" | "batched_suffix";
export type IndexingMode = "none" | "explicit_tags";

export interface AssetUploadResponse {
  asset_id: string;
  filename: string | null;
  modality: "image" | "pdf" | "text_file";
  raw_mime: string;
  raw_bytes: number;
  rendition_profile: string;
  rendition_sha256: string;
  rendition_mime: string;
  rendition_bytes: number;
  width: number;
  height: number;
  original_width: number;
  original_height: number;
  is_animated: boolean;
  warnings: string[];
  est_tokens_by_provider: Record<string, number>;
  thumb_url: string;
}

export interface TextPart {
  type: "text";
  text: string;
}

export interface AssetPart {
  type: "asset";
  asset_id: string;
  modality: "image" | "pdf" | "text_file";
  fallback_text: string;
  label?: string;
}

export type PromptPart = TextPart | AssetPart;

export interface Turn {
  turn_id: string;
  role: "system" | "user" | "assistant";
  parts: PromptPart[];
}

export interface Conversation {
  conversation_id: string;
  turns: Turn[];
}

export interface CompileConfig {
  layout: LayoutMode;
  indexing: IndexingMode;
  rendition_profile: string;
  permutation_seed: number | null;
  reverse_order: boolean;
  tag_template: string;
}

export interface LoggedRun {
  run_id: string;
  sample_id?: string | null;
  timestamp: number;
  ir_hash: string;
  compile_config: CompileConfig;
  compile_config_hash: string;
  provider: string;
  model: string;
  prompt_tokens?: number | null;
  candidates_tokens?: number | null;
  cached_tokens?: number | null;
  total_tokens?: number | null;
  ttft_ms?: number | null;
  total_latency_ms?: number | null;
  raw_output: string;
  expected_answer?: string | null;
  exact_match?: boolean | null;
  permutation_map?: Record<string, string>;
  metadata?: Record<string, unknown>;
}

export interface ValidationResult {
  ok: boolean;
  provider: string;
  image_count: number;
  total_bytes: number;
  estimated_tokens: number;
  errors: string[];
  warnings: string[];
}

export interface CompilePreviewResponse {
  ir_hash: string;
  compile_config_hash: string;
  compiled_turns: Array<{
    turn_id: string;
    role: string;
    parts: Array<
      | { type: "text"; text: string }
      | { type: "asset"; asset_id: string; modality: string; ordinal: number; tag: string | null }
    >;
    permutation_map: Record<string, string>;
  }>;
  validation: ValidationResult;
}
