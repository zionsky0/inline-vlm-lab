import React, { useCallback, useEffect, useRef, useState } from "react";
import { EditorContent, useEditor } from "@tiptap/react";
import StarterKit from "@tiptap/starter-kit";
import { InlineAssetNode } from "./editor/inlineAssetNode";
import { serializeEditorToParts } from "./editor/serialize";
import { MathMarkdown } from "./MathMarkdown";
import type {
  AssetUploadResponse,
  CompileConfig,
  CompilePreviewResponse,
  Conversation,
  IndexingMode,
  LayoutMode,
  LoggedRun,
} from "./types";

const RENDITION_PROFILE = "max1568_rgb_q85_whitebg";

interface StreamPanelState {
  label: string;
  text: string;
  status: "idle" | "streaming" | "done" | "error";
  meta?: string;
}

const EMPTY_PANELS: StreamPanelState[] = [
  { label: "Interleaved · Original Order", text: "", status: "idle" },
  { label: "Interleaved · Reversed Order", text: "", status: "idle" },
  { label: "No-Inlay (batched_prefix) · Original", text: "", status: "idle" },
  { label: "No-Inlay (batched_prefix) · Reversed", text: "", status: "idle" },
];

export default function App() {
  const [token, setToken] = useState<string>(() => localStorage.getItem("inline_vlm_token") || "");
  const [model, setModel] = useState("gemini-4-hydrogen");
  const [layout, setLayout] = useState<LayoutMode>("interleaved");
  const [indexing, setIndexing] = useState<IndexingMode>("none");
  const [permutationSeed, setPermutationSeed] = useState<string>("");
  const [reverseOrder, setReverseOrder] = useState(false);
  const [useFilesApi, setUseFilesApi] = useState(false);
  const [expectedAnswer, setExpectedAnswer] = useState<string>("");
  const [notes, setNotes] = useState<string>("");

  const [health, setHealth] = useState<{ ok: boolean; gemini_key_configured: boolean } | null>(null);
  const [preview, setPreview] = useState<CompilePreviewResponse | null>(null);
  const [exportMsg, setExportMsg] = useState<string>("");
  const [runs, setRuns] = useState<LoggedRun[]>([]);
  const [expandedRunId, setExpandedRunId] = useState<string | null>(null);

  const [panels, setPanels] = useState<StreamPanelState[]>(EMPTY_PANELS);

  const knownAssetsRef = useRef<Set<string>>(new Set());
  const fileInputRef = useRef<HTMLInputElement>(null);
  const tokenRef = useRef<string>(token);
  const uploadHandlerRef = useRef<(files: File[]) => Promise<void>>(async () => {});

  useEffect(() => {
    tokenRef.current = token;
    localStorage.setItem("inline_vlm_token", token);
  }, [token]);

  useEffect(() => {
    fetch("/api/health")
      .then((r) => r.json())
      .then(setHealth)
      .catch(() => setHealth(null));
  }, []);

  const authHeaders = useCallback(
    (): Record<string, string> =>
      tokenRef.current ? { Authorization: `Bearer ${tokenRef.current}` } : {},
    []
  );

  const fetchRuns = useCallback(async () => {
    if (!tokenRef.current) return;
    try {
      const resp = await fetch("/api/runs?limit=50", { headers: authHeaders() });
      if (resp.ok) {
        const data = await resp.json();
        setRuns((data.runs || []) as LoggedRun[]);
      }
    } catch {
      // Ignore transient poll errors
    }
  }, [authHeaders]);

  useEffect(() => {
    if (token) void fetchRuns();
  }, [fetchRuns, token]);

  const editor = useEditor({
    extensions: [
      StarterKit.configure({
        heading: false,
        blockquote: false,
        codeBlock: false,
        bulletList: false,
        orderedList: false,
      }),
      InlineAssetNode.configure({
        validateAssetId: (assetId) => knownAssetsRef.current.has(assetId),
      }),
    ],
    content: "<p>Compare this image with that image.</p>",
    editorProps: {
      handlePaste(_view, event) {
        const items = Array.from(event.clipboardData?.items || []);
        const files = items
          .filter((it) => it.kind === "file" && it.type.startsWith("image/"))
          .map((it) => it.getAsFile())
          .filter((f): f is File => Boolean(f));
        if (files.length > 0) {
          event.preventDefault();
          void uploadHandlerRef.current(files);
          return true;
        }
        return false;
      },
      handleDrop(_view, event) {
        const files = Array.from(event.dataTransfer?.files || [])
          .filter((f) => f.type.startsWith("image/"))
          .sort((a, b) => a.name.localeCompare(b.name));
        if (files.length > 0) {
          event.preventDefault();
          void uploadHandlerRef.current(files);
          return true;
        }
        return false;
      },
    },
  });

  const updateChipAttrs = useCallback(
    (clientId: string, patch: Record<string, unknown>) => {
      if (!editor) return;
      const tr = editor.state.tr;
      let updated = false;
      editor.state.doc.descendants((node, pos) => {
        if (node.type.name === "inlineAsset" && node.attrs.clientId === clientId) {
          tr.setNodeMarkup(pos, undefined, { ...node.attrs, ...patch });
          updated = true;
        }
      });
      if (updated) {
        editor.view.dispatch(tr);
      }
    },
    [editor]
  );

  const insertAndUploadFiles = useCallback(
    async (files: File[]) => {
      if (!editor) return;
      for (const file of files) {
        const clientId = `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
        editor
          .chain()
          .focus()
          .insertContent({
            type: "inlineAsset",
            attrs: {
              clientId,
              assetId: "",
              label: file.name,
              fallbackText: "this image",
              status: "uploading",
            },
          })
          .run();

        try {
          const form = new FormData();
          form.append("file", file);
          const resp = await fetch(`/api/assets?rendition_profile=${RENDITION_PROFILE}`, {
            method: "POST",
            headers: authHeaders(),
            body: form,
          });
          if (!resp.ok) {
            const err = await resp.json().catch(() => ({ detail: resp.statusText }));
            throw new Error(String(err.detail || resp.statusText));
          }
          const data = (await resp.json()) as AssetUploadResponse;
          knownAssetsRef.current.add(data.asset_id);
          const thumbWithToken = `/api${data.thumb_url}&token=${encodeURIComponent(tokenRef.current)}`;
          updateChipAttrs(clientId, {
            assetId: data.asset_id,
            thumbUrl: thumbWithToken,
            status: "ready",
            width: data.width,
            height: data.height,
            bytes: data.rendition_bytes,
            estTokens: data.est_tokens_by_provider.gemini || 0,
            errorMessage: "",
          });
        } catch (err) {
          updateChipAttrs(clientId, {
            status: "error",
            errorMessage: err instanceof Error ? err.message : "Upload failed",
          });
        }
      }
    },
    [authHeaders, editor, updateChipAttrs]
  );

  useEffect(() => {
    uploadHandlerRef.current = insertAndUploadFiles;
  }, [insertAndUploadFiles]);

  const buildConversation = useCallback((): {
    conversation: Conversation;
    stats: ReturnType<typeof serializeEditorToParts>;
    promptSummary: string;
  } | null => {
    if (!editor) return null;
    const stats = serializeEditorToParts(editor);
    let idx = 0;
    const promptSummary = stats.parts
      .map((p) => {
        if (p.type === "text") return p.text;
        idx += 1;
        return `[#${idx}:${p.label || p.asset_id.slice(0, 6)}]`;
      })
      .join("")
      .trim();
    return {
      conversation: {
        conversation_id: "ui_session",
        turns: [{ turn_id: "turn_1", role: "user", parts: stats.parts }],
      },
      stats,
      promptSummary,
    };
  }, [editor]);

  const currentCompileConfig = useCallback(
    (
      overrideLayout?: LayoutMode,
      overrideIndexing?: IndexingMode,
      overrideReverse?: boolean
    ): CompileConfig => ({
      layout: overrideLayout ?? layout,
      indexing: overrideIndexing ?? indexing,
      rendition_profile: RENDITION_PROFILE,
      permutation_seed:
        overrideReverse !== undefined
          ? null
          : permutationSeed.trim() === ""
            ? null
            : Number(permutationSeed),
      reverse_order: overrideReverse ?? reverseOrder,
      tag_template: "[IMG_{n}]",
    }),
    [indexing, layout, permutationSeed, reverseOrder]
  );

  const setPanelAt = useCallback((idx: number, next: StreamPanelState) => {
    setPanels((prev) => prev.map((p, i) => (i === idx ? next : p)));
  }, []);

  const runPreview = useCallback(async () => {
    const built = buildConversation();
    if (!built) return;
    const resp = await fetch("/api/compile/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify({
        conversation: built.conversation,
        compile_config: currentCompileConfig(),
        provider: "gemini",
        use_files_api: useFilesApi,
      }),
    });
    if (resp.ok) {
      setPreview((await resp.json()) as CompilePreviewResponse);
    }
  }, [authHeaders, buildConversation, currentCompileConfig, useFilesApi]);

  const streamIntoPanel = useCallback(
    async (
      cfg: CompileConfig,
      panelIdx: number,
      label: string,
      suiteId?: string
    ) => {
      const built = buildConversation();
      if (!built) return;
      setPanelAt(panelIdx, { label, text: "", status: "streaming" });
      try {
        const resp = await fetch("/api/chat/stream", {
          method: "POST",
          headers: { "Content-Type": "application/json", ...authHeaders() },
          body: JSON.stringify({
            conversation: built.conversation,
            compile_config: cfg,
            provider: "gemini",
            model,
            use_files_api: useFilesApi,
            temperature: 0.0,
            expected_answer: expectedAnswer.trim() || null,
            metadata: {
              suite_id: suiteId || null,
              condition_label: label,
              prompt_summary: built.promptSummary,
              notes: notes.trim() || null,
            },
          }),
        });
        if (!resp.ok || !resp.body) {
          const msg = await resp.text();
          throw new Error(msg || resp.statusText);
        }
        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let acc = "";
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const frames = buffer.split("\n\n");
          buffer = frames.pop() || "";
          for (const frame of frames) {
            const line = frame.split("\n").find((l) => l.startsWith("data: "));
            if (!line) continue;
            const evt = JSON.parse(line.slice(6));
            if (evt.type === "chunk") {
              acc += evt.text;
              setPanelAt(panelIdx, { label, text: acc, status: "streaming" });
            } else if (evt.type === "done") {
              const u = evt.usage || {};
              const meta = `ttft=${evt.ttft_ms?.toFixed?.(0) ?? "?"}ms · total=${evt.total_latency_ms?.toFixed?.(0) ?? "?"}ms · prompt=${u.prompt_tokens ?? "?"} tok`;
              setPanelAt(panelIdx, { label, text: acc, status: "done", meta });
              void fetchRuns();
            } else if (evt.type === "error") {
              throw new Error(evt.message || "Stream error");
            }
          }
        }
      } catch (err) {
        setPanelAt(panelIdx, {
          label,
          text: err instanceof Error ? err.message : "Request failed",
          status: "error",
        });
      }
    },
    [authHeaders, buildConversation, expectedAnswer, fetchRuns, model, notes, setPanelAt, useFilesApi]
  );

  const runFourWaySuite = useCallback(async () => {
    const suiteId = `suite_${Date.now().toString(36)}`;
    const conditions: Array<{ cfg: CompileConfig; label: string; idx: number }> = [
      {
        idx: 0,
        label: `interleaved / ${indexing} · orig`,
        cfg: currentCompileConfig("interleaved", indexing, false),
      },
      {
        idx: 1,
        label: `interleaved / ${indexing} · reversed`,
        cfg: currentCompileConfig("interleaved", indexing, true),
      },
      {
        idx: 2,
        label: `batched_prefix / none · orig`,
        cfg: currentCompileConfig("batched_prefix", "none", false),
      },
      {
        idx: 3,
        label: `batched_prefix / none · reversed`,
        cfg: currentCompileConfig("batched_prefix", "none", true),
      },
    ];
    await Promise.all(
      conditions.map((c) => streamIntoPanel(c.cfg, c.idx, c.label, suiteId))
    );
  }, [currentCompileConfig, indexing, streamIntoPanel]);

  const handleExport = useCallback(async () => {
    const built = buildConversation();
    if (!built) return;
    const resp = await fetch("/api/export/bundle", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify({
        conversation: built.conversation,
        rendition_profile: RENDITION_PROFILE,
      }),
    });
    if (resp.ok) {
      const data = await resp.json();
      setExportMsg(`Exported ${data.rendition_count} rendition(s) to ${data.bundle_dir}`);
    } else {
      setExportMsg(`Export failed: ${resp.statusText}`);
    }
  }, [authHeaders, buildConversation]);

  const handleDownloadJsonl = useCallback(async () => {
    const resp = await fetch("/api/runs/export", { headers: authHeaders() });
    if (!resp.ok) return;
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "inline_vlm_experiments.jsonl";
    a.click();
    URL.revokeObjectURL(url);
  }, [authHeaders]);

  const liveStats = editor ? serializeEditorToParts(editor) : null;
  const blocked = Boolean(liveStats?.hasPendingUploads || liveStats?.hasErrors);

  return (
    <div className="app">
      <header className="topbar">
        <div>
          <h1>inline-vlm-lab</h1>
          <div className="topbar-sub">
            2×2 factorial inline-vs-batched grounding harness{" "}
            {health ? (
              <span className={health.gemini_key_configured ? "pill-ok" : "pill-warn"}>
                · API key {health.gemini_key_configured ? "ready" : "missing"}
              </span>
            ) : (
              <span className="pill-err">· server offline</span>
            )}
          </div>
        </div>
        <div className="token-row">
          <input
            type="password"
            placeholder="Server bearer token"
            value={token}
            onChange={(e) => setToken(e.target.value)}
          />
          <button onClick={runPreview}>Preview IR</button>
          <button onClick={handleExport}>Export Colab Bundle</button>
        </div>
      </header>

      <section className="controls">
        <label>
          Layout
          <select value={layout} onChange={(e) => setLayout(e.target.value as LayoutMode)}>
            <option value="interleaved">interleaved</option>
            <option value="batched_prefix">batched_prefix</option>
            <option value="batched_suffix">batched_suffix</option>
          </select>
        </label>
        <label>
          Indexing
          <select value={indexing} onChange={(e) => setIndexing(e.target.value as IndexingMode)}>
            <option value="none">none</option>
            <option value="explicit_tags">explicit_tags</option>
          </select>
        </label>
        <label>
          <input
            type="checkbox"
            checked={reverseOrder}
            onChange={(e) => setReverseOrder(e.target.checked)}
          />
          Reverse order
        </label>
        <label>
          Perm seed
          <input
            type="number"
            placeholder="none"
            style={{ width: 76 }}
            value={permutationSeed}
            onChange={(e) => setPermutationSeed(e.target.value)}
          />
        </label>
        <label>
          Model
          <input
            type="text"
            style={{ width: 155 }}
            value={model}
            onChange={(e) => setModel(e.target.value)}
          />
        </label>
        <label>
          <input
            type="checkbox"
            checked={useFilesApi}
            onChange={(e) => setUseFilesApi(e.target.checked)}
          />
          Files API
        </label>
        <label>
          Expected
          <input
            type="text"
            placeholder="e.g. 2"
            style={{ width: 84 }}
            value={expectedAnswer}
            onChange={(e) => setExpectedAnswer(e.target.value)}
          />
        </label>
        <label style={{ flex: 1, minWidth: 160 }}>
          Notes
          <input
            type="text"
            placeholder="hypothesis / observation"
            style={{ width: "100%" }}
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
          />
        </label>
      </section>

      <section className="editor-shell">
        <EditorContent editor={editor} />
        <div className="budget-bar">
          <div>
            {liveStats?.imageCount ?? 0} images · ~{liveStats?.estTokens ?? 0} est. tokens ·{" "}
            {((liveStats?.totalBytes ?? 0) / (1024 * 1024)).toFixed(2)} / 100 MB
            {liveStats?.hasPendingUploads && <span className="pill-warn"> · uploading…</span>}
            {liveStats?.hasErrors && <span className="pill-err"> · fix failed chip(s)</span>}
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              multiple
              style={{ display: "none" }}
              onChange={(e) => {
                const files = Array.from(e.target.files || []);
                if (files.length) void insertAndUploadFiles(files);
                e.target.value = "";
              }}
            />
            <button onClick={() => fileInputRef.current?.click()}>Insert Image</button>
            <button
              disabled={blocked || !token}
              onClick={() =>
                void streamIntoPanel(
                  currentCompileConfig(),
                  0,
                  `${layout} / ${indexing} · ${reverseOrder ? "reversed" : "orig"}`
                )
              }
            >
              Run Current
            </button>
            <button
              disabled={blocked || !token}
              onClick={() => {
                const suiteId = `ab_${Date.now().toString(36)}`;
                void streamIntoPanel(
                  currentCompileConfig("interleaved", indexing, reverseOrder),
                  0,
                  `interleaved / ${indexing} · ${reverseOrder ? "reversed" : "orig"}`,
                  suiteId
                );
                void streamIntoPanel(
                  currentCompileConfig("batched_prefix", "none", reverseOrder),
                  2,
                  `batched_prefix / none · ${reverseOrder ? "reversed" : "orig"}`,
                  suiteId
                );
              }}
            >
              A/B Compare
            </button>
            <button
              className="primary"
              disabled={blocked || !token}
              onClick={() => void runFourWaySuite()}
            >
              Run 4× Suite (Order + No-Inlay)
            </button>
          </div>
        </div>
        {exportMsg && <div style={{ fontSize: 12, color: "var(--ok)" }}>{exportMsg}</div>}
      </section>

      <section className="grid-2">
        {panels.map((p, idx) => (
          <div className="panel" key={idx}>
            <h2>
              <span>{p.label}</span>
              <span>{p.meta || p.status}</span>
            </h2>
            {p.text ? (
              <MathMarkdown content={p.text} />
            ) : (
              <div className="stream-out" style={{ color: "var(--muted)" }}>
                Ready.
              </div>
            )}
          </div>
        ))}
      </section>

      {preview && (
        <section className="panel">
          <h2>
            <span>Compiled IR Preview</span>
            <span>
              ir={preview.ir_hash.slice(0, 8)} · cfg={preview.compile_config_hash.slice(0, 8)} ·{" "}
              {preview.validation.ok ? "VALID" : "INVALID"}
            </span>
          </h2>
          <pre className="ir-pre">{JSON.stringify(preview, null, 2)}</pre>
        </section>
      )}

      <section className="panel">
        <h2>
          <span>Saved Experiment Log ({runs.length}) — persisted in data/lab.db &amp; runs/ui_experiments.jsonl</span>
          <span style={{ display: "flex", gap: 8 }}>
            <button onClick={() => void fetchRuns()} disabled={!token}>
              Refresh
            </button>
            <button onClick={() => void handleDownloadJsonl()} disabled={!token}>
              Download JSONL
            </button>
          </span>
        </h2>
        {runs.length === 0 ? (
          <div style={{ fontSize: 13, color: "var(--muted)" }}>
            No logged runs yet. Run any test or 4× Suite to record it here permanently.
          </div>
        ) : (
          <div style={{ overflowX: "auto" }}>
            <table className="runs-table">
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Suite</th>
                  <th>Condition</th>
                  <th>Model</th>
                  <th>Tokens</th>
                  <th>Latency</th>
                  <th>Match</th>
                  <th>Output</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((r) => {
                  const timeStr = new Date(r.timestamp * 1000).toLocaleTimeString();
                  const orderTag = r.compile_config.reverse_order
                    ? "reversed"
                    : r.compile_config.permutation_seed != null
                      ? `seed=${r.compile_config.permutation_seed}`
                      : "orig";
                  const cond = `${r.compile_config.layout} / ${r.compile_config.indexing} (${orderTag})`;
                  const isOpen = expandedRunId === r.run_id;
                  return (
                    <React.Fragment key={r.run_id}>
                      <tr
                        className="runs-row-click"
                        onClick={() => setExpandedRunId(isOpen ? null : r.run_id)}
                      >
                        <td>{timeStr}</td>
                        <td>
                          {r.sample_id ? (
                            <span className="suite-tag">{r.sample_id}</span>
                          ) : (
                            <span style={{ color: "var(--muted)" }}>—</span>
                          )}
                        </td>
                        <td>{cond}</td>
                        <td>{r.model}</td>
                        <td>{r.prompt_tokens ?? "?"}</td>
                        <td>
                          {r.total_latency_ms != null
                            ? `${r.total_latency_ms.toFixed(0)}ms`
                            : "?"}
                        </td>
                        <td>
                          {r.exact_match === true ? (
                            <span className="badge-pass">PASS</span>
                          ) : r.exact_match === false ? (
                            <span className="badge-fail">FAIL</span>
                          ) : (
                            <span style={{ color: "var(--muted)" }}>—</span>
                          )}
                        </td>
                        <td style={{ maxWidth: 360 }}>
                          <div className="math-md--compact">
                            <MathMarkdown content={r.raw_output} />
                          </div>
                        </td>
                      </tr>
                      {isOpen && (
                        <tr>
                          <td colSpan={8}>
                            <div style={{ marginBottom: 10 }}>
                              <MathMarkdown content={r.raw_output} />
                            </div>
                            <pre className="ir-pre">{JSON.stringify(r, null, 2)}</pre>
                          </td>
                        </tr>
                      )}
                    </React.Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
