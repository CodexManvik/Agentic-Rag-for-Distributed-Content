export type AnswerSegment =
  | { kind: "text"; text: string }
  | { kind: "cite"; indices: number[]; raw: string };

const MARKER = /\[(\d{1,2}(?:\s*[,;]\s*\d{1,2})*)\]/g;

/**
 * Split an answer into text and citation-marker segments.
 * Only markers whose indices all exist in `valid` become citations; anything else
 * (e.g. "[0]" or "[7]" with five sources) stays plain text so nothing points at a
 * source that was not returned.
 */
export function splitAnswer(answer: string, valid: Set<number>): AnswerSegment[] {
  const out: AnswerSegment[] = [];
  let last = 0;
  for (const m of answer.matchAll(MARKER)) {
    const indices = m[1].split(/[,;]/).map((n) => Number(n.trim()));
    if (!indices.every((i) => valid.has(i))) continue;
    const start = m.index ?? 0;
    if (start > last) out.push({ kind: "text", text: answer.slice(last, start) });
    out.push({ kind: "cite", indices, raw: m[0] });
    last = start + m[0].length;
  }
  if (last < answer.length) out.push({ kind: "text", text: answer.slice(last) });
  return out;
}

export function hasInlineMarkers(answer: string, valid: Set<number>): boolean {
  return splitAnswer(answer, valid).some((s) => s.kind === "cite");
}

export function formatMs(ms: number): string {
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`;
}
