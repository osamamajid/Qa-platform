import { detectLanguage, matchSpans, queryTerms } from "./text";

test("query terms are normalized like the server (alef, ta marbuta, ال, stopwords)", () => {
  const t = queryTerms("كيف أكتشف الثغرات في الشبكة؟");
  expect(t.has("اكتشف")).toBe(true);
  expect(t.has("ثغر")).toBe(true);      // الثغرات → ثغرات → ثغر
  expect(t.has("شبك")).toBe(true);      // الشبكة → شبكه → شبك (same light stem as the server)
  expect(t.has("كيف")).toBe(false);     // stopword
});

test("matchSpans marks words of a text that match the query, keeping original text", () => {
  const spans = matchSpans("طريقة فحص الثغرات في شبكة الشركة", queryTerms("اكتشاف ثغرات الشبكات"));
  expect(spans.filter((s) => s.hit).map((s) => s.text)).toEqual(["الثغرات", "شبكة"]);
  expect(spans.map((s) => s.text).join("")).toBe("طريقة فحص الثغرات في شبكة الشركة");
});

test("latin terms and C# survive", () => {
  const spans = matchSpans("Using C# with SSH keys", queryTerms("ssh c#"));
  expect(spans.filter((s) => s.hit).map((s) => s.text)).toEqual(["C#", "SSH"]);
});

test("detectLanguage", () => {
  expect(detectLanguage("كيف احمي السيرفر")).toBe("ar");
  expect(detectLanguage("how to fix cors")).toBe("en");
  expect(detectLanguage("كيف اضبط firewall على ubuntu server")).toBe("mixed");
  expect(detectLanguage("   ")).toBe(null);
});

test("normalized stopwords are not highlighted (على, إلى)", () => {
  expect(queryTerms("كيف اضبط الجدار على السيرفر إلى").has("علي")).toBe(false);
});
