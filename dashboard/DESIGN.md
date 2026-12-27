# Dashboard design notes

The dashboard is a working tool for reading backtest evidence, not a landing
page. Every choice below serves one goal: the numbers are the loudest thing on
screen. If a change makes the chrome louder than the data, it is the wrong
change.

Tokens live in `lib/theme.ts` and feed both Tailwind (`tailwind.config.ts`) and
the chart code, which needs raw color values for recharts props.

## Type

- The platform UI font (SF Pro on macOS, Segoe UI on Windows) for all text, and
  the platform monospace for symbols, hashes, code and parameter values. No
  webfont: the dashboard must build offline, and system fonts ship good figures.
- Sizes: page title 20px, section title 15px, body 14px, tables and meta 13px
  and 12px. Nothing below 11px.
- Sentence case everywhere. No uppercase eyebrow labels, no letter-spaced
  kickers above titles.
- `tabular-nums` only where numbers line up in columns (tables, axis ticks,
  live counters). Big standalone figures keep proportional digits.

## Color

- Warm neutral surfaces: page `canvas`, cards `surface`, insets `subtle`,
  hairlines `line`. Text in three steps: `ink`, `ink-soft`, `ink-mute`. Every
  text color clears WCAG AA (4.5:1) on white.
- One accent (`accent`, a deep blue) for links, focus rings and the selected
  tab. It is never a gradient and never glows.
- Semantic text colors: `ok` for gains and passes, `bad` for losses and
  failures, `warn` for "needs attention". A signed number always carries its
  `+`/`−` sign, so color is never the only signal.
- Charts use the validated dataviz palette (`viz` in `lib/theme.ts`):
  - Series: strategy blue, asset buy-and-hold orange, SPY aqua, in that fixed
    order. The two benchmark lines are also dashed, so identity does not depend
    on color.
  - Sign (gain vs loss bars) is blue vs red, not green vs red. Measured with
    the dataviz validator, green/red bars collapse to ΔE 4.1 under
    deuteranopia (fail); blue/red separate at ΔE 23.8 (pass).
  - Gridlines are solid hairlines. Dashes are reserved for thresholds and
    reference lines (median, 95% bar, zero).
  - Meters fill with the accent, then warning, then danger as usage nears its
    cap; the track is a light step of the same hue.

## Shape and depth

- Radius: 6px for cards, inputs, buttons and the modal; 4px for chips and
  small inset tiles. Fully round only for status dots.
- Depth comes from 1px borders. Cards have no shadow. Only floating layers (the
  modal, tooltips, help popovers) get a single soft shadow, because they really
  do sit above the page.
- No gradients, glows, frosted glass, or colored icon tiles.

## Layout and content

- Lists of strategies are tables: one row per strategy, numbers right-aligned,
  details in the strategy modal. Card grids that repeat the same eight labels
  per item are avoided.
- One status signal per fact. The backend idle/running state appears once in
  the top banner and once in the sidebar footer, not in every panel.
- Copy states facts with real numbers ("29 strategies tested on 195 symbols"),
  not greetings or slogans. Empty states say what is missing and why.
- Values that were never measured render as "—", never as `0.00` or `+0.00%`.
  A holdout that never ran is "not run", not "0 trades".
