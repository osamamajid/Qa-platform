import { useEffect, useRef, useState } from "react";

export const prefersReducedMotion = () =>
  typeof window !== "undefined" && !!window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

/** Animates a number from → to (e.g. 50 candidates narrowing to 10). Instant when motion is reduced. */
export function CountUp({ from, to, ms = 700, className = "" }: { from: number; to: number; ms?: number; className?: string }) {
  const reduce = prefersReducedMotion();
  const [v, setV] = useState(reduce ? to : from);
  const raf = useRef(0);
  useEffect(() => {
    if (reduce) { setV(to); return; }
    const t0 = performance.now();
    const step = (t: number) => {
      const k = Math.min(1, (t - t0) / ms);
      const e = 1 - Math.pow(1 - k, 3);
      setV(Math.round(from + (to - from) * e));
      if (k < 1) raf.current = requestAnimationFrame(step);
    };
    raf.current = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf.current);
  }, [from, to, ms, reduce]);
  return <span className={`tabular-nums ${className}`}>{v}</span>;
}
