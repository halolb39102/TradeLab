import type { Config } from "tailwindcss";
import { palette, viz } from "./lib/theme";

const config: Config = {
  content: [
    "./app/**/*.{ts,tsx}",
    "./components/**/*.{ts,tsx}",
    "./lib/**/*.{ts,tsx}",
  ],
  theme: {
    extend: {
      fontFamily: {
        sans: [
          "ui-sans-serif", "-apple-system", "BlinkMacSystemFont", '"Segoe UI"',
          "Roboto", '"Helvetica Neue"', "Arial", "sans-serif",
        ],
        mono: ["ui-monospace", '"SF Mono"', "SFMono-Regular", "Menlo", "Consolas", "monospace"],
      },
      fontSize: {
        "2xs": ["11px", { lineHeight: "16px" }],
      },
      colors: {
        ...palette,
        viz: {
          1: viz.series1,
          2: viz.series2,
          3: viz.series3,
          gain: viz.gain,
          loss: viz.loss,
          warning: viz.warning,
          critical: viz.critical,
          neutral: viz.neutral,
        },
      },
      boxShadow: {
        overlay: "0 2px 6px rgba(27,27,25,.06), 0 12px 32px -8px rgba(27,27,25,.20)",
      },
    },
  },
  plugins: [],
};

export default config;
