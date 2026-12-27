/**
 * Design tokens, shared by Tailwind (tailwind.config.ts) and the chart code,
 * which needs raw color values for recharts props. See DESIGN.md.
 */

/** Interface colors. Every text step clears 4.5:1 on white. */
export const palette = {
  canvas: "#f7f7f5",
  surface: "#ffffff",
  subtle: "#f2f2ef",
  line: "#e4e3de",
  "line-strong": "#cfcec8",
  ink: "#1b1b19",
  "ink-soft": "#52514e",
  "ink-mute": "#6f6e69",
  accent: "#1c5cab",
  "accent-soft": "#edf3fb",
  ok: "#107a3f",
  "ok-soft": "#eaf4ed",
  warn: "#8f5d00",
  "warn-soft": "#faf2e1",
  bad: "#b42318",
  "bad-soft": "#fbeceb",
} as const;

/**
 * Chart colors, from the validated dataviz reference palette. Series keep this
 * fixed order (strategy, asset buy-and-hold, SPY). Gain/loss uses the blue/red
 * diverging pair: green/red fails the colorblind separation check.
 */
export const viz = {
  series1: "#2a78d6",
  series2: "#eb6834",
  series3: "#1baf7a",
  gain: "#2a78d6",
  loss: "#d03b3b",
  good: "#0ca30c",
  warning: "#fab219",
  critical: "#d03b3b",
  neutral: "#898781",
  grid: "#e1e0d9",
  baseline: "#c3c2b7",
  axis: "#6f6e69",
  reference: "#52514e",
} as const;
