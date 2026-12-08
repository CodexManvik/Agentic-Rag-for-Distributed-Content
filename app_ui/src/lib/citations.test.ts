import { describe, expect, it } from "vitest";
import { formatMs, hasInlineMarkers, splitAnswer } from "./citations";

describe("splitAnswer", () => {
  const valid = new Set([1, 2, 3]);
  it("turns valid markers into cite segments", () => {
    const s = splitAnswer("RRF fuses ranks [1]. Also see [2, 3].", valid);
    expect(s.filter((x) => x.kind === "cite").map((x) => (x as { indices: number[] }).indices)).toEqual([[1], [2, 3]]);
  });
  it("leaves markers that point at missing sources as text", () => {
    const s = splitAnswer("Claim [9] and [0].", valid);
    expect(s).toEqual([{ kind: "text", text: "Claim [9] and [0]." }]);
  });
  it("round-trips text without markers", () => {
    expect(hasInlineMarkers("plain answer", valid)).toBe(false);
  });
  it("preserves all text", () => {
    const text = "a [1] b [2][3] c";
    const joined = splitAnswer(text, valid).map((x) => (x.kind === "text" ? x.text : x.raw)).join("");
    expect(joined).toBe(text);
  });
});

describe("formatMs", () => {
  it("formats", () => {
    expect(formatMs(850)).toBe("850 ms");
    expect(formatMs(2500)).toBe("2.5 s");
  });
});
