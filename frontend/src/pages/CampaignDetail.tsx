import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";

import { ApiError, api } from "../api/client";
import type { Applicant, Campaign, EntityType, ReidentifyResult } from "../api/types";

type Tab = "upload" | "results" | "export" | "reidentify";

type SseEvent =
  | { event: "start"; total: number }
  | { event: "file_start"; index: number; filename: string }
  | {
      event: "file_done";
      index: number;
      filename: string;
      status: "accepted";
      pseudonym_id: number;
      identifier_count: number;
    }
  | {
      event: "file_done";
      index: number;
      filename: string;
      status: "skipped";
      reason: string;
    }
  | { event: "done"; accepted: number; skipped: string[] };

export default function CampaignDetail() {
  const { id = "" } = useParams<{ id: string }>();
  const [tab, setTab] = useState<Tab>("upload");
  const [campaign, setCampaign] = useState<Campaign | null>(null);
  const [applicants, setApplicants] = useState<Applicant[]>([]);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const [c, a] = await Promise.all([api.campaigns.get(id), api.campaigns.applicants(id)]);
      setCampaign(c);
      setApplicants(a);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load campaign.");
    }
  }, [id]);

  useEffect(() => {
    if (id) load();
  }, [id, load]);

  if (error) {
    return (
      <div className="container">
        <div className="card stack">
          <h1>Campaign error</h1>
          <div className="badge draft">{error}</div>
          <Link to="/campaigns">← Back to campaigns</Link>
        </div>
      </div>
    );
  }
  if (!campaign) return <div className="container"><div className="subtle">Loading…</div></div>;

  return (
    <div className="container stack">
      <div>
        <Link to="/campaigns" className="subtle">← All campaigns</Link>
        <h1 style={{ marginTop: 8 }}>{campaign.name}</h1>
        <div className="subtle">
          ID <code>{campaign.id}</code> · {applicants.length} applicant(s) · status{" "}
          <span className={`badge ${campaign.status === "re-identified" ? "reidentified" : campaign.status}`}>
            {campaign.status}
          </span>
        </div>
      </div>

      <div className="tabs">
        {(["upload", "results", "export", "reidentify"] as Tab[]).map((t) => (
          <button key={t} className={tab === t ? "active" : ""} onClick={() => setTab(t)}>
            {tabLabel(t)}
          </button>
        ))}
      </div>

      {tab === "upload" ? <UploadTab id={id} onChange={load} /> : null}
      {tab === "results" ? <ResultsTab id={id} applicants={applicants} onChange={load} /> : null}
      {tab === "export" ? <ExportTab id={id} hasApplicants={applicants.length > 0} /> : null}
      {tab === "reidentify" ? <ReidentifyTab id={id} onChange={load} /> : null}
    </div>
  );
}

function tabLabel(t: Tab): string {
  switch (t) {
    case "upload": return "1. Upload PDFs";
    case "results": return "2. Pseudonymisation results";
    case "export": return "3. Export to cloud AI";
    case "reidentify": return "4. Re-identify";
  }
}

// --- Upload tab ---------------------------------------------------------

interface FileProgress {
  filename: string;
  status: "processing" | "accepted" | "skipped";
  pseudonymId?: number;
  identifierCount?: number;
  reason?: string;
  startedAt: number;
  finishedAt?: number;
}

function UploadTab({ id, onChange }: { id: string; onChange: () => Promise<void> }) {
  const [files, setFiles] = useState<File[]>([]);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<FileProgress[]>([]);
  const [total, setTotal] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const abortRef = useRef<AbortController | null>(null);

  // Cancel any in-flight upload when the component unmounts (e.g. user
  // navigates back to the campaign list mid-upload). Without this the read
  // loop keeps running and setProgress fires on an unmounted component.
  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    if (!files.length) return;
    setBusy(true);
    setError(null);
    setProgress([]);
    setTotal(files.length);

    const fd = new FormData();
    for (const f of files) fd.append("files", f, f.name);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const response = await fetch(
        `/api/campaigns/${encodeURIComponent(id)}/upload-stream`,
        {
          method: "POST",
          body: fd,
          headers: { Accept: "text/event-stream" },
          signal: controller.signal,
        },
      );
      if (!response.ok || !response.body) {
        throw new Error(
          `Upload failed: ${response.status} ${response.statusText}`,
        );
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        // SSE frames are separated by a blank line (\n\n).
        let frameEnd: number;
        while ((frameEnd = buffer.indexOf("\n\n")) !== -1) {
          const frame = buffer.slice(0, frameEnd);
          buffer = buffer.slice(frameEnd + 2);
          const dataLine = frame
            .split("\n")
            .find((l) => l.startsWith("data:"));
          if (!dataLine) continue;
          // One malformed frame must not kill the stream.
          let parsed: SseEvent;
          try {
            parsed = JSON.parse(dataLine.slice(5).trim()) as SseEvent;
          } catch (parseErr) {
            console.warn("Skipping malformed SSE frame:", parseErr, dataLine);
            continue;
          }
          handleEvent(parsed);
        }
      }

      setFiles([]);
      if (fileInputRef.current) fileInputRef.current.value = "";
      await onChange();
    } catch (err) {
      // Abort during unmount surfaces as DOMException name="AbortError" —
      // ignore it so we don't update unmounted state.
      if (err instanceof DOMException && err.name === "AbortError") return;
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      abortRef.current = null;
      setBusy(false);
    }
  }

  function handleEvent(event: SseEvent) {
    switch (event.event) {
      case "start":
        setTotal(event.total);
        return;
      case "file_start":
        setProgress((prev) => [
          ...prev,
          {
            filename: event.filename,
            status: "processing",
            startedAt: Date.now(),
          },
        ]);
        return;
      case "file_done":
        setProgress((prev) =>
          prev.map((row, i) =>
            i === event.index
              ? {
                  ...row,
                  status: event.status,
                  pseudonymId:
                    event.status === "accepted" ? event.pseudonym_id : undefined,
                  identifierCount:
                    event.status === "accepted"
                      ? event.identifier_count
                      : undefined,
                  reason: event.status === "skipped" ? event.reason : undefined,
                  finishedAt: Date.now(),
                }
              : row,
          ),
        );
        return;
      case "done":
        // Final summary is implicit in the per-file rows; nothing to do.
        return;
    }
  }

  const acceptedCount = progress.filter((p) => p.status === "accepted").length;
  const skippedCount = progress.filter((p) => p.status === "skipped").length;
  const doneCount = acceptedCount + skippedCount;

  return (
    <form className="card stack" onSubmit={submit}>
      <h2>Upload tabular CV PDFs</h2>
      <input
        ref={fileInputRef}
        className="input"
        type="file"
        accept=".pdf,application/pdf"
        multiple
        disabled={busy}
        onChange={(e) => setFiles(Array.from(e.target.files ?? []))}
      />
      {files.length ? (
        <div className="subtle">
          Ready to upload: {files.length} file(s){" "}
          ({files.map((f) => f.name).join(", ")})
        </div>
      ) : null}
      {error ? <div className="badge draft">{error}</div> : null}
      <div className="row" style={{ justifyContent: "flex-end" }}>
        <button className="btn primary" type="submit" disabled={busy || !files.length}>
          {busy
            ? `Uploading… (${doneCount} / ${total})`
            : `Upload & pseudonymise (${files.length})`}
        </button>
      </div>

      {progress.length ? (
        <div className="stack" style={{ marginTop: 4 }}>
          <div className="subtle">
            {doneCount} of {total} processed — {acceptedCount} accepted,{" "}
            {skippedCount} skipped.
          </div>
          <table className="data">
            <thead>
              <tr>
                <th style={{ width: 32 }}></th>
                <th>File</th>
                <th>Result</th>
                <th style={{ width: 90 }}>Time</th>
              </tr>
            </thead>
            <tbody>
              {progress.map((row, i) => (
                <tr key={i}>
                  <td>{statusIcon(row.status)}</td>
                  <td><code>{row.filename}</code></td>
                  <td>
                    {row.status === "processing"
                      ? <span className="subtle">running…</span>
                      : row.status === "accepted"
                        ? <>Applicant&nbsp;{row.pseudonymId} · {row.identifierCount} identifier(s)</>
                        : <span style={{ color: "var(--danger)" }}>{row.reason}</span>}
                  </td>
                  <td className="subtle">
                    {row.finishedAt
                      ? `${((row.finishedAt - row.startedAt) / 1000).toFixed(1)} s`
                      : ""}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
    </form>
  );
}

function statusIcon(status: FileProgress["status"]): string {
  switch (status) {
    case "processing": return "⏳";
    case "accepted": return "✓";
    case "skipped": return "⊘";
  }
}

// --- Results tab --------------------------------------------------------

const PII_TYPES: EntityType[] = ["NAME", "DOB", "ADDRESS", "EMAIL", "PHONE"];

function ResultsTab({
  id,
  applicants,
  onChange,
}: {
  id: string;
  applicants: Applicant[];
  onChange: () => Promise<void>;
}) {
  if (!applicants.length) {
    return (
      <div className="card subtle">
        No applicants yet. Upload PDFs first.
      </div>
    );
  }
  return (
    <div className="stack">
      {applicants.map((a) => (
        <ResultsCard key={a.pseudonym_id} campaignId={id} applicant={a} onChange={onChange} />
      ))}
    </div>
  );
}

function ResultsCard({
  campaignId,
  applicant,
  onChange,
}: {
  campaignId: string;
  applicant: Applicant;
  onChange: () => Promise<void>;
}) {
  const preRef = useRef<HTMLPreElement>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [info, setInfo] = useState<string | null>(null);

  // Read window.getSelection() and translate it to character offsets relative
  // to this applicant's <pre>. Returns null if the selection is empty or
  // outside this card.
  function captureSelectionRange(): { start: number; end: number; text: string } | null {
    const pre = preRef.current;
    if (!pre) return null;
    const sel = window.getSelection();
    if (!sel || sel.rangeCount === 0 || sel.isCollapsed) return null;
    const range = sel.getRangeAt(0);
    if (!pre.contains(range.startContainer) || !pre.contains(range.endContainer)) return null;

    // The <pre> contains a single text node (we render `{pseudonymised_text}`
    // directly). DOM offsets within that text node map 1:1 to string offsets.
    const startContainerOffset = offsetWithinPre(pre, range.startContainer, range.startOffset);
    const endContainerOffset = offsetWithinPre(pre, range.endContainer, range.endOffset);
    const start = Math.min(startContainerOffset, endContainerOffset);
    const end = Math.max(startContainerOffset, endContainerOffset);
    if (end <= start) return null;
    const text = pre.textContent ?? "";
    return { start, end, text: text.slice(start, end) };
  }

  async function markAs(type: EntityType) {
    setError(null);
    setInfo(null);
    const sel = captureSelectionRange();
    if (!sel) {
      setError("Select missed PII inside this applicant's text first.");
      return;
    }
    setBusy(true);
    try {
      await api.campaigns.addManualIdentifier(campaignId, applicant.pseudonym_id, {
        type,
        start: sel.start,
        end: sel.end,
      });
      setInfo(`Marked "${truncate(sel.text, 40)}" as ${type}.`);
      window.getSelection()?.removeAllRanges();
      await onChange();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not mark identifier.");
    } finally {
      setBusy(false);
    }
  }

  async function undoIdentifier(identifierId: number) {
    setError(null);
    setInfo(null);
    setBusy(true);
    try {
      await api.campaigns.deleteManualIdentifier(
        campaignId,
        applicant.pseudonym_id,
        identifierId,
      );
      setInfo("Manual mark removed.");
      await onChange();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not remove identifier.");
    } finally {
      setBusy(false);
    }
  }

  const manualIdentifiers = applicant.identifiers.filter((i) => i.is_manual);

  return (
    <div className="card stack">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <h2>Applicant {applicant.pseudonym_id}</h2>
        <span className="subtle">
          {applicant.identifiers.length} identifier(s) detected · source{" "}
          <code>{applicant.source_filename}</code>
        </span>
      </div>
      <div>
        <h3>Pseudonymised text (this is what the cloud AI will see)</h3>
        <pre
          ref={preRef}
          style={{
            background: "var(--surface-elev)",
            border: "1px solid var(--border)",
            borderRadius: 6,
            padding: 10,
            fontSize: 12.5,
            whiteSpace: "pre-wrap",
            wordBreak: "break-word",
            margin: 0,
            maxHeight: 320,
            overflow: "auto",
          }}
        >
          {applicant.pseudonymised_text}
        </pre>
      </div>
      <div className="stack" style={{ gap: 6 }}>
        <div className="subtle" style={{ fontSize: 12 }}>
          Spotted PII the model missed, or want to extend an existing slot? Select text above and click a type:
        </div>
        <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
          {PII_TYPES.map((t) => (
            <button
              key={t}
              type="button"
              className="btn"
              disabled={busy}
              onClick={() => markAs(t)}
              style={{ padding: "4px 10px", fontSize: 12 }}
            >
              {t}
            </button>
          ))}
        </div>
        {error ? <div className="badge draft">{error}</div> : null}
        {info ? <div className="subtle" style={{ fontSize: 12 }}>{info}</div> : null}
      </div>
      {manualIdentifiers.length ? (
        <div className="stack" style={{ gap: 6 }}>
          <div className="subtle" style={{ fontSize: 12 }}>
            Manually marked / extended ({manualIdentifiers.length}) — click ✕ to undo:
          </div>
          <div className="stack" style={{ gap: 4 }}>
            {manualIdentifiers.map((i) => (
              <div
                key={i.id ?? `${i.slot}-${i.value}`}
                className="row"
                style={{ alignItems: "center", gap: 8, fontSize: 12 }}
              >
                <span
                  className="badge"
                  style={{ minWidth: 64, textAlign: "center" }}
                >
                  {i.type}
                </span>
                <code style={{ flex: 1, wordBreak: "break-word" }}>{truncate(i.value, 80)}</code>
                <button
                  type="button"
                  className="btn"
                  disabled={busy || i.id == null}
                  onClick={() => i.id != null && undoIdentifier(i.id)}
                  title="Undo this manual mark"
                  style={{ padding: "2px 8px", fontSize: 12 }}
                >
                  ✕
                </button>
              </div>
            ))}
          </div>
        </div>
      ) : null}
    </div>
  );
}

function offsetWithinPre(pre: HTMLElement, container: Node, offset: number): number {
  // Walks the <pre>'s text-node children, summing text lengths until we hit
  // `container`, then adds `offset`. Works whether the pre has a single text
  // node or several (e.g. browsers sometimes split long strings).
  let total = 0;
  const walker = document.createTreeWalker(pre, NodeFilter.SHOW_TEXT);
  let node = walker.nextNode();
  while (node) {
    if (node === container) return total + offset;
    total += (node.textContent ?? "").length;
    node = walker.nextNode();
  }
  // Container wasn't a text node descendant — fall back to total length.
  return total;
}

function truncate(s: string, n: number): string {
  return s.length > n ? `${s.slice(0, n - 1)}…` : s;
}

// --- Export tab ---------------------------------------------------------

// Prompt the HR user can copy into the cloud AI alongside the exported file.
// The two "Keep …" lines are what makes the cloud AI's response round-trip
// cleanly back into the Re-identify tab. Without them the join either
// drops every row (no applicant_id) or returns zero matches (wrong wrapper
// key).
const CLOUD_PROMPT_TEMPLATE = `Analyse the following JSON file with pseudonymised applicant data. Check whether each applicant meets the requirements for the job posting.

Requirements:
- [Requirement 1]
- [Requirement 2]
- [Requirement 3]

Return a JSON file that lists every applicant and indicates whether each requirement is met. Keep the "applicant_id" field for each applicant. For every requirement, add two fields: a true/false field, and a separate "<requirement>_reason" field with a one-sentence justification or a short quote from the applicant's data. Keep the "applicants": [...] structure.

Sort the list so applicants who meet all requirements appear at the top.`;

function ExportTab({ id, hasApplicants }: { id: string; hasApplicants: boolean }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  async function download() {
    setBusy(true);
    setError(null);
    try {
      const { blob, filename } = await api.campaigns.exportJson(id);
      triggerDownload(blob, filename);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Download failed.");
    } finally {
      setBusy(false);
    }
  }

  async function copyPrompt() {
    try {
      await navigator.clipboard.writeText(CLOUD_PROMPT_TEMPLATE);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      setError("Could not copy to clipboard — please select the text manually.");
    }
  }

  return (
    <div className="stack">
      <div className="card stack">
        <h2>Export pseudonymised JSON</h2>
        <div className="subtle">
          One JSON file with the campaign ID and an <code>applicants</code> list (each entry has{" "}
          <code>applicant_id</code> and <code>pseudonymised_text</code>). Hand the file to the cloud
          AI; come back with the verdicts to the Re-identify tab.
        </div>
        {error ? <div className="badge draft">{error}</div> : null}
        <div>
          <button className="btn primary" type="button" onClick={download} disabled={!hasApplicants || busy}>
            {busy ? "Preparing…" : "Download JSON"}
          </button>
        </div>
      </div>

      <div className="card stack">
        <h2>Prompt template for the cloud AI</h2>
        <div className="subtle">
          Paste this prompt into the cloud AI alongside the downloaded file. Replace the
          three placeholders with the requirements for the role.
        </div>
        <pre
          style={{
            background: "var(--surface-elev)",
            border: "1px solid var(--border)",
            borderRadius: 6,
            padding: 12,
            fontSize: 13,
            lineHeight: 1.5,
            whiteSpace: "pre-wrap",
            wordBreak: "break-word",
            margin: 0,
          }}
        >
          {CLOUD_PROMPT_TEMPLATE}
        </pre>
        <div className="row" style={{ justifyContent: "flex-end" }}>
          <button className="btn" type="button" onClick={copyPrompt}>
            {copied ? "Copied!" : "Copy prompt"}
          </button>
        </div>
      </div>
    </div>
  );
}

// --- Re-identify tab ----------------------------------------------------

function ReidentifyTab({ id, onChange }: { id: string; onChange: () => Promise<void> }) {
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<ReidentifyResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loadingPrevious, setLoadingPrevious] = useState(true);

  // Load any prior re-identification when the tab opens. The join is replayed
  // server-side from the stored cloud-response file, so manual edits to the
  // mapping made after the upload show up here too.
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const previous = await api.campaigns.getReidentified(id);
        if (!cancelled) setResult(previous);
      } catch (err) {
        if (!cancelled)
          setError(err instanceof ApiError ? err.message : "Could not load previous re-identification.");
      } finally {
        if (!cancelled) setLoadingPrevious(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [id]);

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    if (!file) return;
    setBusy(true);
    setError(null);
    try {
      setResult(await api.campaigns.reidentify(id, file));
      setFile(null);
      await onChange();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Re-identify failed.");
    } finally {
      setBusy(false);
    }
  }

  function downloadJoined() {
    if (!result) return;
    const cloudKeys = Array.from(
      new Set(result.rows.flatMap((r) => Object.keys(r.cloud_fields))),
    );
    const headers = ["applicant_id", "name", "email", "phone", "address", "dob", ...cloudKeys];
    const lines = [headers.join(",")];
    for (const row of result.rows) {
      const cells = [
        String(row.applicant_id),
        row.name ?? "",
        row.email ?? "",
        row.phone ?? "",
        row.address ?? "",
        row.dob ?? "",
        ...cloudKeys.map((k) => row.cloud_fields[k] ?? ""),
      ].map(csvEscape);
      lines.push(cells.join(","));
    }
    // CRLF line endings + UTF-8 BOM so Excel detects the encoding correctly
    // and German umlauts in re-identified names render without mojibake.
    const csv = "﻿" + lines.join("\r\n");
    triggerDownload(
      new Blob([csv], { type: "text/csv;charset=utf-8" }),
      `joined_${id}.csv`,
    );
  }

  const hasPrevious = result !== null;
  return (
    <div className="stack">
      <form className="card stack" onSubmit={submit}>
        <h2>{hasPrevious ? "Replace cloud-AI response" : "Upload cloud-AI response"}</h2>
        <div className="subtle">
          {hasPrevious
            ? "Uploading a new file replaces the current re-identification. The file must contain an "
            : "The file must contain an "}
          <code>applicant_id</code> column matching the pseudonyms you exported. Any other columns
          flow through as cloud fields and join with the original identities from the (still
          unlocked) mapping table.
        </div>
        <input
          className="input"
          type="file"
          accept=".csv,.json,application/json,text/csv"
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
        />
        {file ? <div className="subtle">Selected: {file.name}</div> : null}
        {error ? <div className="badge draft">{error}</div> : null}
        <div className="row" style={{ justifyContent: "flex-end" }}>
          <button className="btn primary" type="submit" disabled={busy || !file}>
            {busy ? "Joining…" : hasPrevious ? "Replace re-identification" : "Re-identify"}
          </button>
        </div>
      </form>

      {loadingPrevious ? (
        <div className="card subtle">Loading previous re-identification…</div>
      ) : null}

      {result ? (
        <div className="card stack">
          <div className="row" style={{ justifyContent: "space-between" }}>
            <div>
              <h2>Joined results</h2>
              <div className="subtle">
                Matched {result.matched} applicant(s).
                {result.unmatched_pseudonym_ids.length
                  ? ` Unmatched in mapping: ${result.unmatched_pseudonym_ids.join(", ")}.`
                  : ""}
                {result.last_response_filename && result.last_response_uploaded_at ? (
                  <>
                    <br />
                    Source: <code>{result.last_response_filename}</code>, uploaded{" "}
                    {formatTimestamp(result.last_response_uploaded_at)}.
                  </>
                ) : null}
              </div>
            </div>
            <button className="btn" type="button" onClick={downloadJoined}>
              Download joined CSV
            </button>
          </div>
          <table className="data">
            <thead>
              <tr>
                <th>ID</th>
                <th>Name</th>
                <th>Email</th>
                <th>Phone</th>
                <th>Address</th>
                <th>DOB</th>
                <th>Cloud fields</th>
              </tr>
            </thead>
            <tbody>
              {result.rows.map((row) => (
                <tr key={row.applicant_id}>
                  <td>{row.applicant_id}</td>
                  <td>{row.name ?? "—"}</td>
                  <td>{row.email ?? "—"}</td>
                  <td>{row.phone ?? "—"}</td>
                  <td>{row.address ?? "—"}</td>
                  <td>{row.dob ?? "—"}</td>
                  <td>
                    {Object.entries(row.cloud_fields).map(([k, v]) => (
                      <div key={k}>
                        <span className="subtle">{k}:</span> {v}
                      </div>
                    ))}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
    </div>
  );
}

// --- helpers ------------------------------------------------------------

function triggerDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  // Defer revoke so Safari has time to start the download before the URL
  // becomes invalid.
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

function csvEscape(value: string): string {
  if (/[,"\n\r]/.test(value)) {
    return `"${value.replace(/"/g, '""')}"`;
  }
  return value;
}

function formatTimestamp(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString();
}
