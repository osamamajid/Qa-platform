/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        paper: "#F5F7F7", ink: { DEFAULT: "#102A33", soft: "#4A616A", faint: "#7D8F95" },
        line: "#D5DEE0", teal: { DEFAULT: "#0E7C86", dark: "#0A5F67", wash: "#E3F1F2" },
        accepted: { DEFAULT: "#2F855A", wash: "#E6F2EB" }, amber: { DEFAULT: "#C9821B", wash: "#FBF1E1" },
        danger: "#B42318",
      },
      fontFamily: {
        sans: ['"IBM Plex Sans Arabic"', "system-ui", "sans-serif"],
        mono: ['"IBM Plex Mono"', "ui-monospace", "monospace"],
      },
      borderRadius: { sm: "3px", DEFAULT: "6px", lg: "10px" },
    },
  },
  plugins: [],
};
