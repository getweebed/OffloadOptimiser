# Page rules for published / standalone HTML pages

Copy this file to `agy-kit/page-rules.md` before the project's first page (`WORKFLOW.md` section 3). The maker builds to these rules and the checker checks them. The lead owns the copy.

## Must (or the page breaks or fails accessibility/layout)
- One self-contained HTML file starting with `<!DOCTYPE html>` (inline CSS and JS, unless the project plan specifies a multi-file build).
- **No broken external assets:** if hosting offline or in a strict sandbox, keep images as inline SVG or small `data:` URIs and avoid fragile hotlinked images.
- `<title>`: concise, descriptive page title.
- `<meta name="viewport" content="width=device-width, initial-scale=1">`.
- **Works at 360–400 px (phone) and desktop widths with zero sideways page scroll:** `margin: 0` on `body`, comfortable side padding (at least 16 px), `min-width: 0` on flex/grid children, wide tables wrapped in `overflow-x: auto`.
- **Readable in both light and dark mode:** explicit page background and sufficient contrast (`color-scheme: light dark`, explicit text/surface colors).
- **Immediate readability:** core content visible on load without mandatory scroll/click traps (`<details>` is fine for optional detail).
- **Safe scripts:** keep inline `<script>` at the end of `<body>`, wrapped in a block `{ ... }` or IIFE so errors cannot blank the page.

## Look and writing
- Clear hierarchy, intentional typography, and concrete human-sounding prose—no generic AI filler.
- Project-specific rules below override general defaults.

## This project's own rules
- <none yet>
