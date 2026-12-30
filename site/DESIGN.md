# Design of the app and the website (4.0)

One system for both. Rule: each screen answers one question, and Home holds only what someone needs first.

| | App | Website |
|---|---|---|
| 1 | Home: check a leaf, plants to look at again, open tasks, call an expert, last checks | Home: what it is, open or download, a real answer screen, the 13 crops |
| 2 | Check leaf: crop, live camera, gallery, many plants, crop not here | How to use: four real screens, photo comparison, limits |
| 3 | My checks: search, filters, one plant over time | Crops: search, every disease, how well it was tested |
| 4 | Do now: open steps for each plant | Accuracy: results, limits, crop by crop |
| 5 | From Home (side bar on wide screens): Guide, Weather, plant in 3D, Settings | Get help. Get the app is linked from Home and the footer |

**Navigation.** Bottom bar with icon and word on phones; side bar (app, from 900 px) or top links (website, from 1041 px) on wide screens.

**Type.** Manrope for English headings, Inter for English text, Noto Sans Devanagari, Telugu, Tamil and Kannada. All bundled, nothing is loaded from a font service. Main text is never under 17 px on phones.

**Colour.** Tokens are at the top of `app/src/app.css` and `site/style.css`.

| | Light | Dark |
|---|---|---|
| Primary, pressed | #116344, #0A422F | #73D6A3 |
| Secondary, accent | #65A94C, #C6E86D | #C6E86D |
| Background, surface | #F5F8F1, #FFFFFF | #091611, #11231B (raised #193227) |
| Heading, body, supporting | #10251D, #30473D, #53685D | #F4FAF5, #DCE8E0, #AEC4B6 |
| Border | #DCE7DC | #2B4537 |
| Info, warning, urgent | #2468AC, #A75A00, #C52F32 | #FFD17B (warning), #FF8181 (urgent) |

Warning and urgent text on its pale ground uses a slightly darker brown (#8A4A00) and red (#B3262A) so that it passes 4.5:1. Severity colours are used only for severity, always with an icon and words.

**Shape.** Cards 18 to 24 px, buttons 18 px, 1 px outline. Targets are at least 48 px, main buttons 56 px.

**Plants.** All 13 crops are drawn by the app's own code (`app/src/lib/botany.ts`, WebGL, no library). They always show a healthy plant and say that they are a drawing. Still pictures come from the same code (`node scripts/plants.mjs`) and are what most screens use; the 3D code is loaded only when someone opens the viewer.

**Movement.** A short fade between screens, no blur. A plant sways for nine seconds and stops. Nothing moves with "less movement" on, in the app or on the device.

**Truth.** Accuracy, crops, diseases, app version, size and SHA-256 are read from the model, the app and the APK at build time. Help numbers and their sources are in `facts.json`. Screens on the website are made by `app/e2e/site-shots.mjs`; run it again when the app changes.

Build: `npm run site` in `app/` (output in `site/dist/`). Test: `npm run site:test`.
