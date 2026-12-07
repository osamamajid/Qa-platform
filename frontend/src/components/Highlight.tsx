import { useMemo } from "react";
import { matchSpans, queryTerms } from "../hooks/text";

/** Marks words that match the query (same normalization as the server), so users see WHY a result matched. */
export function Highlight({ text, query }: { text: string; query: string }) {
  const spans = useMemo(() => matchSpans(text, queryTerms(query)), [text, query]);
  return (
    <>
      {spans.map((s, i) => (s.hit ? <mark key={i} className="hl">{s.text}</mark> : <span key={i}>{s.text}</span>))}
    </>
  );
}
