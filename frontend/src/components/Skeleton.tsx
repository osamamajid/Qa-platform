/** Placeholder shaped like a search result (rank column, title, tags, answer panel). */
export function ResultSkeleton({ n = 3 }: { n?: number }) {
  return (
    <ol aria-hidden className="space-y-0">
      {Array.from({ length: n }, (_, i) => (
        <li key={i} className="grid grid-cols-[auto_1fr] gap-x-5 border-b border-line py-6">
          <div className="flex w-10 flex-col items-center gap-3"><div className="sk h-7 w-6" /><div className="sk h-5 w-6" /></div>
          <div className="space-y-3">
            <div className="sk h-6 w-3/4" />
            <div className="flex gap-2"><div className="sk h-4 w-14" /><div className="sk h-4 w-16" /></div>
            <div className="sk h-16 w-full" />
          </div>
        </li>
      ))}
    </ol>
  );
}
