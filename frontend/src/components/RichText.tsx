import { Fragment } from "react";
import { Highlight } from "./Highlight";

/** Renders user text safely: paragraphs, ``` fenced code ``` and `inline code`.
 *  Everything is a React text node — user HTML is shown as text, never parsed. */
export function RichText({ text, className = "", query }: { text: string; className?: string; query?: string }) {
  const parts = text.split(/```[a-zA-Z]*\n?([\s\S]*?)```/g);
  return (
    <div className={`space-y-3 leading-8 ${className}`}>
      {parts.map((part, i) =>
        i % 2 === 1 ? (
          <pre key={i} dir="ltr" className="overflow-x-auto rounded bg-ink px-4 py-3 text-left font-mono text-[13px] leading-6 text-paper">
            {part.replace(/\n$/, "")}
          </pre>
        ) : (
          part.split(/\n{2,}|\n/).filter((p) => p.trim()).map((p, j) => (
            <p key={`${i}-${j}`} dir="auto">
              {p.split(/`([^`]+)`/g).map((s, k) =>
                k % 2 ? <code key={k} dir="ltr" className="rounded-sm bg-teal-wash px-1.5 py-0.5 font-mono text-[0.85em] text-teal-dark">{s}</code>
                  : <Fragment key={k}>{query ? <Highlight text={s} query={query} /> : s}</Fragment>)}
            </p>
          ))
        ),
      )}
    </div>
  );
}
