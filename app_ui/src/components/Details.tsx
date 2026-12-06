import type { ChatMessage } from "../api";
import { formatMs } from "../lib/citations";
import { Icon } from "./Icon";

export const NODE_LABELS: Record<string, string> = {
  normalize_query: "Normalizing query",
  planning: "Planning sub-queries",
  retrieval: "Retrieving passages",
  adequacy: "Checking retrieval quality",
  reformulation: "Reformulating queries",
  synthesis: "Writing answer",
  citation_validation: "Validating citations",
  finalize: "Finalizing",
  abstain: "Declining to answer",
};

export function nodeLabel(raw: string): string {
  const name = raw.replace(/^agent:|^tool:|^workflow:/, "");
  return NODE_LABELS[name] ?? name.replace(/([a-z])([A-Z])/g, "$1 $2").replace(/_/g, " ");
}

export function Details({ msg }: { msg: ChatMessage }) {
  const rq = msg.retrieval_quality;
  const timings = Object.entries(msg.stage_timings ?? {}).sort(([, a], [, b]) => b - a);
  const total = timings.reduce((s, [, v]) => s + v, 0);
  const trace = msg.trace ?? [];
  const subs = msg.sub_queries ?? [];
  if (!rq && timings.length === 0 && trace.length === 0 && subs.length === 0 && typeof msg.confidence !== "number") return null;

  const summary = [
    total > 0 ? formatMs(total) : null,
    rq ? `${rq.chunk_count} passages from ${rq.source_diversity} ${rq.source_diversity === 1 ? "source" : "sources"}` : null,
  ].filter(Boolean).join(" · ");

  return (
    <details className="details">
      <summary>
        <span>How this was answered{summary ? <span style={{ fontWeight: 400, color: "var(--muted)" }}> ({summary})</span> : null}</span>
        <span className="chev"><Icon name="chevron" size={16} /></span>
      </summary>
      <div className="details-body">
        {(rq || typeof msg.confidence === "number") && (
          <div>
            <h4 className="h-sm">Retrieval</h4>
            <div className="stat-grid">
              {typeof msg.confidence === "number" && <div className="stat"><b>{Math.round(msg.confidence * 100)}%</b><span>Model-reported confidence</span></div>}
              {rq && <div className="stat"><b>{rq.chunk_count}</b><span>Passages retrieved</span></div>}
              {rq && <div className="stat"><b>{rq.source_diversity}</b><span>Distinct sources</span></div>}
              {rq && <div className="stat"><b>{rq.max_score.toFixed(3)}</b><span>Top retrieval score</span></div>}
              {rq && <div className="stat"><b>{rq.avg_score.toFixed(3)}</b><span>Mean retrieval score</span></div>}
            </div>
            {msg.short_circuited && <p style={{ font: "400 12.5px/1.4 var(--font-ui)", color: "var(--muted)", margin: "8px 0 0" }}>The supervisor short-circuited part of the pipeline for this question.</p>}
          </div>
        )}
        {subs.length > 0 && (
          <div>
            <h4 className="h-sm">Sub-queries searched</h4>
            <div className="chips">{subs.map((q, i) => <span className="chip" key={i}>{q}</span>)}</div>
          </div>
        )}
        {timings.length > 0 && (
          <div>
            <h4 className="h-sm">Time per stage</h4>
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              {timings.map(([stage, ms]) => (
                <div className="bar-row" key={stage}>
                  <span style={{ overflowWrap: "anywhere" }}>{nodeLabel(stage)}</span>
                  <div className="bar-track" role="img" aria-label={`${Math.round(total > 0 ? (ms / total) * 100 : 0)} percent of total time`}>
                    <div className="bar-fill" style={{ width: `${total > 0 ? (ms / total) * 100 : 0}%` }} />
                  </div>
                  <span className="tnum" style={{ textAlign: "right", fontWeight: 600 }}>{formatMs(ms)}</span>
                </div>
              ))}
            </div>
          </div>
        )}
        {trace.length > 0 && (
          <div>
            <h4 className="h-sm">Agent trace</h4>
            <ol className="trace-list">
              {trace.map((t, i) => (
                <li key={i}>
                  <span className={`tag ${t.status === "ok" ? "ok" : t.status === "failed" ? "failed" : ""}`}>{t.status}</span>
                  <span><b style={{ fontWeight: 600 }}>{nodeLabel(t.node)}</b>{t.detail ? <span style={{ color: "var(--muted)" }}>: {t.detail}</span> : null}</span>
                </li>
              ))}
            </ol>
          </div>
        )}
      </div>
    </details>
  );
}
