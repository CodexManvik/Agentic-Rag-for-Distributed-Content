import type { StreamCitation } from "../api";

export function sourceMeta(c: StreamCitation): string {
  return [c.source_type, c.section, c.page_number ? `page ${c.page_number}` : null].filter(Boolean).join(", ");
}

interface Props {
  citations: StreamCitation[];
  activeIndex?: number | null;
  inline: boolean;
  onOpen: (index: number) => void;
}

export function Sources({ citations, activeIndex, inline, onOpen }: Props) {
  if (citations.length === 0) return null;
  return (
    <section className="sources" aria-label="Sources">
      <div className="sources-head">
        {citations.length} {citations.length === 1 ? "source" : "sources"} retrieved
        {inline ? "" : " for this answer. The answer text does not mark which claim uses which source."}
      </div>
      {citations.map((c) => {
        const meta = sourceMeta(c);
        return (
          <button key={c.index} type="button" className="source-row" aria-pressed={activeIndex === c.index} onClick={() => onOpen(c.index)}>
            <span className="source-num">{c.index}</span>
            <span>
              <span className="source-name">{c.source}</span>
              {meta && <div className="source-meta">{meta}</div>}
              <span className="source-peek">{c.snippet}</span>
            </span>
            <span className="source-open">View passage</span>
          </button>
        );
      })}
    </section>
  );
}
