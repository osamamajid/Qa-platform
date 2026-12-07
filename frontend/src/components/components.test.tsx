import { render, screen } from "@testing-library/react";
import { RichText } from "./RichText";
import { RelevanceTrace } from "./RelevanceTrace";
import { timeAgo } from "../hooks/format";

test("RichText never injects HTML from user text", () => {
  const { container } = render(<RichText text={'كيف امنع <script>alert(1)</script> هنا'} />);
  expect(container.querySelector("script")).toBeNull();
  expect(container.textContent).toContain("<script>alert(1)</script>");
});

test("RichText renders fenced code blocks and inline code in LTR", () => {
  const { container } = render(<RichText text={"شغّل الأمر:\n```\nufw enable\n```\nثم `ufw status`"} />);
  const pre = container.querySelector("pre");
  expect(pre?.textContent).toBe("ufw enable");
  expect(pre?.getAttribute("dir")).toBe("ltr");
  expect(container.querySelector("p code")?.textContent).toBe("ufw status");
});

test("RelevanceTrace shows which stages found the result", () => {
  render(<RelevanceTrace retrieval={{ bm25: 3.1, dense: 0.4 }} semantic={0.42} ranking={1.8} />);
  expect(screen.getByLabelText(/BM25/)).toHaveAttribute("data-hit", "true");
  expect(screen.getByLabelText(/TF-IDF/)).toHaveAttribute("data-hit", "false");
  expect(screen.getByText("0.42")).toBeInTheDocument();
});

test("timeAgo formats Arabic relative time", () => {
  const now = new Date("2026-12-07T10:00:00Z");
  expect(timeAgo("2026-12-07T09:58:00Z", now)).toBe("قبل 2 دقيقة");
  expect(timeAgo("2026-12-04T10:00:00Z", now)).toBe("قبل 3 يوم");
});
