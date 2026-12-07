import { detectLanguage } from "../hooks/text";

const LABEL = { ar: "عربي", en: "English", mixed: "مختلط عربي/English" } as const;

/** Live hint under the search box: the search handles all three, the hint just confirms what it sees. */
export function LanguageHint({ text }: { text: string }) {
  const lang = detectLanguage(text);
  if (!lang) return null;
  return (
    <span className="lang-hint inline-flex items-center gap-1.5 rounded-full border border-line bg-white px-2.5 py-0.5 text-xs text-ink-soft" key={lang}>
      <span className={`h-1.5 w-1.5 rounded-full ${lang === "ar" ? "bg-teal" : lang === "en" ? "bg-amber" : "bg-accepted"}`} />
      اللغة: {LABEL[lang]}
    </span>
  );
}
