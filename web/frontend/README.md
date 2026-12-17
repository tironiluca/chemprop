# Chemprop UI — frontend

Angular single-page app for the Chemprop UI. See [`../README.md`](../README.md) for how to run the
whole thing; this file covers the frontend alone.

```bash
npm ci
npm start      # dev server on :4200, proxying /api to the backend on :8000
npm run build  # production bundle into dist/frontend/browser
```

Layout:

| Path | Contents |
| --- | --- |
| `src/app/core/` | typed API client and the response types |
| `src/app/charts/` | parity plot, error histogram, loss curves — plain SVG, no chart library |
| `src/app/pages/` | one lazily-loaded component per route |
| `src/app/shared/` | status badge, stat tile, column picker |
| `src/styles.scss` | design tokens, light and dark |

Chart colours come from a palette validated for colour-vision deficiency against both the light and
dark chart surfaces; each chart also ships a table view, so no value is reachable only by hovering.
