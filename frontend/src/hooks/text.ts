/** Client-side mirror of ai_engine.preprocessing (normalize + lexical tokens + light stem),
 *  used only to highlight which words of a result match the user's query. */
const DIACRITICS = /[ؐ-ًؚ-ٰٟۖ-ۭـ]/g;
const AR = /[؀-ۿ]/;


function normWord(w: string): string {
  let t = w.normalize("NFKC").toLowerCase().replace(DIACRITICS, "");
  t = t.replace(/[إأآٱ]/g, "ا").replace(/ى/g, "ي").replace(/ة/g, "ه").replace(/ؤ/g, "و").replace(/ئ/g, "ي");
  t = t.replace(/^([a-z])\+\+$/, "$1plusplus").replace(/^([a-z])#$/, "$1sharp");
  return t.replace(/[^\p{L}\p{N}]/gu, "");
}

const STOP = new Set(`في من الي على عن مع هل ما ماذا كيف لماذا متي اين هو هي هم انا انت هذا هذه ذلك تلك التي الذي
الذين او ثم قد لا لم لن ان كان يكون بعد قبل عند كل اي احد بين حتي اذا لكن رغم ايضا شنو منو شلون
اريد ابي استطيع اقدر يمكن ممكن طريقه افضل كيفيه عمل اعمل
the a an to of in on for is are how what why do does with my and or can i from by be this that s t d m`.split(/\s+/).map((w) => normWord(w)));

function stem(t: string): string {
  if (!AR.test(t)) return t;
  for (const p of ["وال", "بال", "كال", "فال", "لل", "ال"]) {
    if (t.startsWith(p) && t.length - p.length >= 3) { t = t.slice(p.length); break; }
  }
  for (const s of ["ات", "ين", "ون", "ها", "ه"]) {
    if (t.endsWith(s) && t.length - s.length >= 3) { t = t.slice(0, -s.length); break; }
  }
  return t;
}

function term(w: string): string | null {
  const n = normWord(w);
  if (!n || STOP.has(n) || (n.length < 2 && !/^[a-z]$/.test(n))) return null;
  return stem(n);
}

export function queryTerms(query: string): Set<string> {
  const out = new Set<string>();
  for (const w of query.split(/\s+/)) {
    const t = term(w);
    if (t) out.add(t);
  }
  return out;
}

export interface Span { text: string; hit: boolean }

/** Splits text into spans (whitespace kept), marking words whose normalized stem is in `terms`. */
export function matchSpans(text: string, terms: Set<string>): Span[] {
  if (!terms.size) return [{ text, hit: false }];
  const spans: Span[] = [];
  for (const part of text.split(/(\s+)/)) {
    if (!part) continue;
    const m = part.match(/^([^\p{L}\p{N}#+]*)([\p{L}\p{N}#+]+?)([^\p{L}\p{N}#+]*)$/u);
    const core = m ? m[2] : part;
    const t = /\S/.test(part) ? term(core) : null;
    if (t && terms.has(t) && m) {
      if (m[1]) spans.push({ text: m[1], hit: false });
      spans.push({ text: core, hit: true });
      if (m[3]) spans.push({ text: m[3], hit: false });
    } else {
      spans.push({ text: part, hit: false });
    }
  }
  return spans;
}

export function detectLanguage(text: string): "ar" | "en" | "mixed" | null {
  const ar = (text.match(/[؀-ۿ]/g) ?? []).length;
  const la = (text.match(/[A-Za-z]/g) ?? []).length;
  if (ar + la === 0) return null;
  const r = ar / (ar + la);
  return r > 0.7 ? "ar" : r < 0.3 ? "en" : "mixed";
}
