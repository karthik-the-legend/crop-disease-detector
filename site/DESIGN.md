# Design of the app and the website

One system for both. Rule: each screen answers one question, and Home holds only what someone needs first.

| | App tabs | Website pages |
|---|---|---|
| 1 | Home: check a leaf, plants to look at again, last 2 checks (photo tips before the first check), call an expert | Home: what it is, open or download, a real answer, three links, call an expert |
| 2 | Check leaf: crop, camera, many plants, crop not here | How to use: four real screens, photo tips, extras |
| 3 | Guide: diseases by crop | Crops: every disease, and how well it was tested |
| 4 | Weather: good time to spray | Accuracy: results, limits, crop by crop |
| 5 | My checks | Get help |
| | Settings: gear on Home | Get the app: linked from Home and the footer |

**Navigation.** Bottom bar with icon and word on phones, side rail (app) or top links (website) on wide screens.

**Type.** Anek, one scale. App: 25 title, 19 heading, 17 text, 15 small. Website: 28-48 title, 20-24 heading, 17-18 text, 15-16 small. Main text is never under 17 px.

**Colour.** From the logo and the app. Ink #10201A, dark green #123C33 to #3D7343 for actions, #10231C to #1D4A37 for the call card and footer, leaf green #A5DF74 for highlights, pale green #EEF6E2 / #F8FCF1 ground, white cards, the logo's gold #FEBD02 for step numbers, cream #FFECC2 for cautions. The app also has a dark screen. Severity colours only for severity, always with an icon and words.

**Shape.** Cards 16 px, buttons 14 px, 1 px outline, no shadows on the page. Targets at least 48 px, call button 92 px.

**Truth.** Accuracy, crops, diseases, app version, size and SHA-256 are read from the model, the app and the APK at build time. Help numbers and their sources are in `facts.json`. Screens are made by `app/e2e/site-shots.mjs`; run it again when the app changes.

Build: `npm run site` in `app/` (output in `site/dist/`). Test: `npm run site:test`.
