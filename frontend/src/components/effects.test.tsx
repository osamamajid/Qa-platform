import { act, render, screen } from "@testing-library/react";
import { Highlight } from "./Highlight";
import { CountUp } from "./CountUp";
import { ToastProvider, useToast } from "./Toast";
import { LanguageHint } from "./LanguageHint";

test("Highlight marks query words with <mark> and keeps text intact", () => {
  const { container } = render(<Highlight text="طريقة فحص الثغرات في شبكة الشركة" query="اكتشاف ثغرات الشبكات" />);
  expect([...container.querySelectorAll("mark")].map((m) => m.textContent)).toEqual(["الثغرات", "شبكة"]);
  expect(container.textContent).toBe("طريقة فحص الثغرات في شبكة الشركة");
});

test("CountUp ends at the target value and shows it immediately when motion is reduced", () => {
  window.matchMedia = ((q: string) => ({ matches: q.includes("reduce"), addEventListener() {}, removeEventListener() {} })) as any;
  render(<CountUp from={50} to={10} />);
  expect(screen.getByText("10")).toBeInTheDocument();
});

function Fire() {
  const toast = useToast();
  return <button onClick={() => toast("نُشرت الإجابة")}>go</button>;
}

test("toast appears in a polite live region", () => {
  render(<ToastProvider><Fire /></ToastProvider>);
  act(() => screen.getByText("go").click());
  expect(screen.getByRole("status")).toHaveTextContent("نُشرت الإجابة");
});

test("LanguageHint names the detected language", () => {
  render(<LanguageHint text="كيف اضبط firewall على ubuntu server" />);
  expect(screen.getByText(/مختلط/)).toBeInTheDocument();
});
