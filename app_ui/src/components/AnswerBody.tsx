import type { StreamCitation } from "../api";
import { splitAnswer } from "../lib/citations";

interface Props {
  text: string;
  citations: StreamCitation[];
  streaming?: boolean;
  activeIndex?: number | null;
  onOpenCitation?: (index: number) => void;
}

/** Renders answer text; [n] markers that match a returned source become buttons that open the passage. */
export function AnswerBody({ text, citations, streaming, activeIndex, onOpenCitation }: Props) {
  const valid = new Set(citations.map((c) => c.index));
  const segments = splitAnswer(text, valid);
  return (
    <div className={`answer${streaming ? " is-streaming" : ""}`}>
      {segments.map((seg, i) =>
        seg.kind === "text" ? (
          <span key={i}>{seg.text}</span>
        ) : (
          <span key={i} className="cite-group">
            {seg.indices.map((n) => {
              const c = citations.find((x) => x.index === n);
              return (
                <button
                  key={n}
                  type="button"
                  className="cite"
                  aria-expanded={activeIndex === n}
                  aria-label={`Source ${n}${c ? `: ${c.source}` : ""}. Show supporting passage`}
                  onClick={() => onOpenCitation?.(n)}
                >
                  {n}
                </button>
              );
            })}
          </span>
        ),
      )}
    </div>
  );
}
