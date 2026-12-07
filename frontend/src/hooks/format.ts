export function timeAgo(iso: string, now: Date = new Date()): string {
  const s = Math.max(0, (now.getTime() - new Date(iso).getTime()) / 1000);
  const units: [number, string][] = [[31536000, "سنة"], [2592000, "شهر"], [86400, "يوم"], [3600, "ساعة"], [60, "دقيقة"]];
  for (const [sec, name] of units) if (s >= sec) return `قبل ${Math.floor(s / sec)} ${name}`;
  return "الآن";
}

export const LANG_LABEL: Record<string, string> = { ar: "عربي", en: "English", mixed: "مختلط" };
