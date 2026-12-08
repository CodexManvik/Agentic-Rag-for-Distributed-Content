import { useEffect, useRef } from "react";
import type { StreamCitation } from "../api";
import { Icon } from "./Icon";

interface Props {
  citation: StreamCitation;
  total: number;
  onClose: () => void;
  onStep: (delta: number) => void;
}

function safeHttp(url?: string | null): string | null {
  if (!url) return null;
  try {
    const u = new URL(url);
    return u.protocol === "http:" || u.protocol === "https:" ? u.toString() : null;
  } catch {
    return null;
  }
}

export function EvidencePanel({ citation: c, total, onClose, onStep }: Props) {
  const closeRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  useEffect(() => closeRef.current?.focus(), [c.index]);

  const link = safeHttp(c.url);
  return (
    <aside className="evidence" aria-label={`Source ${c.index} passage`}>
      <div className="topbar" style={{ justifyContent: "space-between" }}>
        <div>
          <div style={{ font: "600 14px/1.2 var(--font-ui)" }}>Source {c.index} of {total}</div>
          <div style={{ font: "400 12px/1.3 var(--font-ui)", color: "var(--muted)" }}>Supporting passage</div>
        </div>
        <div style={{ display: "flex", gap: 2 }}>
          {total > 1 && (
            <>
              <button type="button" className="icon-btn" aria-label="Previous source" onClick={() => onStep(-1)} style={{ transform: "rotate(90deg)" }}><Icon name="chevron" /></button>
              <button type="button" className="icon-btn" aria-label="Next source" onClick={() => onStep(1)} style={{ transform: "rotate(-90deg)" }}><Icon name="chevron" /></button>
            </>
          )}
          <button ref={closeRef} type="button" className="icon-btn" aria-label="Close passage" onClick={onClose}><Icon name="close" /></button>
        </div>
      </div>
      <div style={{ overflowY: "auto", padding: 20, display: "flex", flexDirection: "column", gap: 18 }}>
        <div>
          <h2 style={{ font: "600 17px/1.3 var(--font-ui)", margin: 0, overflowWrap: "anywhere" }}>{c.source}</h2>
        </div>
        <dl className="kv">
          {c.source_type && (<><dt>Type</dt><dd>{c.source_type}</dd></>)}
          {c.section && (<><dt>Section</dt><dd>{c.section}</dd></>)}
          {c.page_number ? (<><dt>Page</dt><dd className="tnum">{c.page_number}</dd></>) : null}
        </dl>
        <figure style={{ margin: 0 }}>
          <figcaption className="h-sm">Excerpt from the retrieved chunk (first 420 characters)</figcaption>
          <blockquote className="passage" style={{ margin: 0 }}>{c.snippet || "No excerpt was returned for this source."}</blockquote>
        </figure>
        {link && (
          <a href={link} target="_blank" rel="noreferrer noopener" style={{ font: "600 13px/1.3 var(--font-ui)", color: "var(--accent)", overflowWrap: "anywhere" }}>
            Open original document
          </a>
        )}
      </div>
    </aside>
  );
}
