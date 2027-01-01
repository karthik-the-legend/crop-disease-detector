# Audit report, version 4.0

30 December 2026. Written after an audit that assumed the earlier work was wrong. Every result below comes from a run on this computer.
**Nothing here was tested on an Android phone or emulator.** App tests ran in desktop Edge at phone sizes. That is not native Android testing, and automated journeys are not research with farmers.

## Update: version 4.0.1

The rest of this report describes 4.0. Version 4.0.1 (30 December 2026, version code 9) fixes lag. The model, diseases, advice and accuracy figures are unchanged.

Measured in desktop Edge slowed down 6 times, not on a phone:

| | 4.0 | 4.0.1 |
|---|---|---|
| Longest freeze after opening | 3.4 to 4.9 s | about 0.6 s |
| Tapping a tab | 0.14 to 0.43 s | mostly 0.05 to 0.1 s; Scan, first time, about 0.3 s |
| Freezes in 6 s of camera | about 0.18 s | none |
| Opening the 3D plant | 0.8 to 1.9 s | 0.1 to 0.3 s |

Tests: unit 36 of 36; app 308 passed, with the `cameras` group failing under heavy computer load and then passing 6 of 6 when run again; 45 of 45 answers identical; APK contents 7 of 7; website 119 of 119.

SHA-256 of `CropDiseaseDetector-4.0.1.apk`: `26370de8609d2c44da1663ef7c188f807d31435e1d3dc141341f9c09b3d161d6`

## 1. What works

- Leaf check on the device, without internet: 13 crops, 35 diseases and problems, five languages, light and dark.
- Live camera with light, leaf and sharpness hints; gallery; phone camera; framing; clear refusal of dark, blurry or unreadable photos.
- Result beside a real example, comparison viewer, "Where it looked" from the model's own output, steps to tick, follow-up after three days, reading aloud.
- Up to 20 photos at once, saved checks, plant timeline, to-do list, guide, weather, 3D plant for each crop, helpline and KVK contacts.
- Website: six pages in five languages, with the app and the APK inside.

The "app reminds you" text means a card on the Home screen. The app does not send phone notifications.

## 2. Faults found by this audit and fixed

| Area | Fault | Test that now guards it |
|---|---|---|
| Model | Broken numbers from the model could still become an answer | unit, `faults` |
| Privacy | The Android app contacted the project's advice server each time a result opened. No photo or result was sent. The server offers no advice, so the address is now switched off | `apk.mjs`, `privacy` |
| Camera | Gave up when the camera was busy for a moment, could not recover, and could leave the camera on | `cameras` |
| History | A deleted check left a copy of its photo; deleting in the middle split a plant's timeline | `audit` |
| History | A full phone lost the check without a word | `audit` |
| To do | A plant later found healthy stayed on the list | `audit` |
| Weather | A late answer could appear under another town; an open page never refreshed; one of several towns with the same name was picked without asking | `audit` |
| Links | A damaged link gave an empty screen | `audit` |
| Text | Tamil and Kannada words cut in the middle, clipped Tamil buttons, touching buttons | `words-*` |
| Text size | At 200% text, pages were wider than the phone | `journeys` |
| Wording | Two Tamil spellings of "phone", two Hindi words for the camera frame, one awkward Telugu line | by eye |
| Website | Hindi first picture took 3.1 s on slow 3G | `site.mjs speed` |

## 3. The 18 regression checks

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Predictions match the baseline | Pass | 45 of 45 identical to 3.1, gap 0 |
| 2 | Crop uses its own model classes | Pass | unit test over all crops |
| 3 | Result opens the right guidance | Pass | 46 answers in five languages; advice files locked by checksum |
| 4 | Model failure is never "healthy" | Pass | unit, `faults` |
| 5 | Weak result is never certain | Pass | `results`, `bad` |
| 6 | Failed photo invents nothing | Pass | `bad`, `many`, `faults` |
| 7 | Overlay comes from the model | Pass | shown only with real output for the answer on screen: `phone`, `leaves` |
| 8 | Saved results stay correct | Pass | `phone`, `leaves`, `audit` |
| 9 | Counts match the photos processed | Pass | `many` |
| 10 | No claim about the whole field | Pass | notice above the counts |
| 11 | Weather shows its update time | Pass | `audit` |
| 12 | Works without internet | Pass | `offline`, website `app` |
| 13 | Expert help in reach | Pass | `leaves`, `site.mjs use`. No call was made |
| 14 | Five languages render | Pass | `words-*`, `languages`, `fonts.mjs` |
| 15 | Deleting does what it says | Pass | `audit`, `phone` |
| 16 | Website offers the same APK | Pass | same SHA-256 |
| 17 | Fallback without 3D | Pass | `plant3d` |
| 18 | Accuracy figures match the evidence | Pass | unit test against `training/results.json` |

## 4. Test results

All on the final build, 30 December 2026.

| Test | Result |
|---|---|
| Type check with unused-code checks | Clean |
| Unit tests | 36 of 36 |
| Browser tests of the app | 310 of 310 |
| Results screen, 46 answers in five languages | Correct in all five (inside the 310) |
| Website: layout, use, app, speed | 119 of 119 |
| Files inside the APK, run in desktop Edge | 7 of 7 |
| Memory over repeated use | Level |
| Production builds: web, Android, website | Built |

**Failed tests:** none on the final build. Failures on the way were fixed and are listed in section 2. One full run on 30 December was thrown away because the computer ran out of memory and the test programs could not start.

**Not run:** Android emulator or phone; screen readers (TalkBack); battery; ESLint, because the project has none. The compiler's checks for unused code are used instead.

## 5. Model

- The model file, class list, preprocessing, thresholds, decision rules and advice text are unchanged, and locked by checksum.
- 45 comparison photos: identical answers to 3.1, score gap 0.
- 58 field photos: the app and the Python model gave the same answer for all of them, 52 correct. The app refused 2 more for quality.
- Published accuracy is unchanged and matches `training/results.json`: 170 of 210 (81%), sick leaves only 109 of 146 (75%). A strong match was wrong 19 times in 142, about 1 in 7 or 8.

## 6. Speed and memory

Measured in Edge on this computer, slowed down 4 times. Three runs of each version, in turn, middle value. **The computer was short of memory during these runs, and results moved a lot between runs.** Use them only to compare the two versions.

| | 3.1 | 4.0 |
|---|---|---|
| First paint | 1.6 s | 1.5 s |
| Home ready | 1.9 s | 1.7 s |
| Files for Home, without the model | 325 KB | 285 KB |
| First leaf check | 5.0 s (4.2 to 5.3) | 5.7 s (3.0 to 6.4) |
| Later leaf checks | 1.7 s | 1.1 s |
| Peak memory after 4 checks | 272 MB | 245 MB |
| Live camera ready from a cold start | not in 3.1 | 7.8 s (4.8 to 14.7) |
| 3D plant ready | not measured | 7.1 s |
| 3D while turning | not measured | 60 frames a second |

Two earlier runs with more memory free: 4.0 had Home ready in 1.0 and 1.4 s, a first check in 2.6 and 3.0 s, and the camera ready in 3.2 and 2.2 s. One run of 3.1 gave 1.4 s and 2.4 s. The first check in 4.0 may therefore be a little slower than in 3.1. The cause was not found.

The model is 4.5 MB. Memory stayed level over 8 checks of a 12-megapixel photo and 8 visits to the 3D plant (4.1 to 4.7 MB of page memory). Battery use was not measured.

Website on simulated slow 3G, main picture: English 1.5 s, Hindi 1.7 s; the Tamil page counted its headline, 0.7 s. The limit is 2.5 s.

## 7. Languages, offline, privacy, accessibility

- **Languages:** 13 screens in five languages at 320, 360 and 390 px have no cut word or clipped button. 91 new texts still need a native speaker: [TRANSLATION-REVIEW.md](TRANSLATION-REVIEW.md).
- **Offline:** after one visit the browser app checks leaves with no network. The APK holds the model and all fonts and pictures.
- **Privacy:** every request during a check and on seven more screens was recorded: none left the device. Weather sends a town name or a position rounded to one decimal to Open-Meteo, only when used. The Share button opens the phone's own share menu, only when tapped. The Android app asks for internet, camera and approximate location.
- **Accessibility:** automated WCAG 2.2 AA checks in light and dark, buttons at least 48 px, text up to 200%, reduced motion, keyboard use. Automated checks do not find everything.

## 8. The 25 journeys

All were run automatically with existing test photos.

| # | Journey | Covered by |
|---|---|---|
| 1-3 | Kannada start, Tamil cotton, Telugu tomato | `flow-kn`, `flow-ta`, `flow-te`, `words-*` |
| 4 | Hindi reading aloud | `journeys` (a stand-in voice; real voices depend on the phone) |
| 5 | No internet | `offline` |
| 6-7 | Too dark, blurry | `faults`, `hints` |
| 8 | Crop not offered | `leaves` |
| 9-10 | Unsure, healthy | `results`, `flow-*` |
| 11-12 | Compare, where it looked | `phone`, `flow-*` |
| 13-14 | Many photos, one fails | `many` |
| 15-17 | Tick a task, check again, older photos | `leaves`, `phone` |
| 18-19 | Weather by town name, weather unavailable | `weather` |
| 20 | Expert help | `site.mjs use` |
| 21-22 | Change language half way, large text | `journeys` |
| 23 | No 3D | `plant3d` |
| 24 | Interrupted during a check | `journeys` |
| 25 | Website on a small phone | `site.mjs layout`, `speed` |

## 9. The four review passes

1. **Function and navigation:** source read in full; the history, link, storage and camera faults above.
2. **Look and type:** retaken screens inspected in five languages; cut words and touching buttons found by eye.
3. **Model, plants, speed, offline:** all 48 example photos looked at, none obviously wrong. An expert has not confirmed them.
4. **Accessibility, languages, privacy, regression:** the 200% text and advice server faults.

## 10. Screenshot coverage

178 of 178 reference pictures are in [COVERAGE.md](COVERAGE.md). Each single screen was retaken in 4.0; the 3.1 overview sheets are replaced by the sheets in [before-after](before-after/). The pictures were taken before the camera and 200% text fixes, which do not change these screens at normal text size.

## 11. Known limits

- Never tried on a real phone: camera, light, voices, memory and battery there are unknown.
- The APK is a debug build signed with a debug key, meant for sharing directly, not for the Play Store.
- A strong match is still wrong about 1 time in 7 or 8. Test photos came from the internet, not from farmers using this app. Rice and cotton were tested only on photos like those the model learned from.
- Squash is labelled "not yet tested" although 6 of 6 test photos were right. The label was left as it is.
- No botanist has checked the drawings. The rice leaf is drawn from general knowledge; the orange and squash outlines come from diseased leaves.
- The right to use the logo picture is not confirmed. PlantVillage's licence needs checking at its source.
- The live camera page crashed once while this computer was out of memory. The cause was not proven.

## 12. Build and install

See [BUILD.md](BUILD.md). In short, from `app/`: `npm ci`, `npm run build`, `npm test`, `npm run e2e`, `npm run android`, then `gradlew assembleDebug` in `app/android`, and `npm run site` for the website.

To install: copy the APK to the phone, tap it, allow installs from that source, tap Update. Do not uninstall the old app first: that deletes saved checks.

**The file:** `CropDiseaseDetector-4.0.apk`, 14.9 MB, version code 8, Android 7 or newer, signed with the same key as 3.1.
SHA-256 `12d836a409c962b6fd5ad052837e6c2e45e749d89b5f97831ffb5322de37ccd1`. The website offers the same file.

## 13. Files changed since 3.1

**New (76)**

- `app/e2e/`: apk.mjs, leaks.mjs, model.mjs, pictures.mjs, plants-speed.mjs, results.mjs, speed.mjs
- `app/e2e/data/`: model.json
- `app/public/botany/`: Apple-leaf.webp, Apple-small.webp, Apple.webp, Cherryincludingsour-leaf.webp, Cherryincludingsour-small.webp, Cherryincludingsour.webp, Cornmaize-leaf.webp, Cornmaize-small.webp, Cornmaize.webp, Cotton-leaf.webp, Cotton-small.webp, Cotton.webp, Grape-leaf.webp, Grape-small.webp, Grape.webp, Orange-leaf.webp, Orange-small.webp, Orange.webp, Peach-leaf.webp, Peach-small.webp, Peach.webp, Pepperbell-leaf.webp, Pepperbell-small.webp, Pepperbell.webp, Potato-leaf.webp, Potato-small.webp, Potato.webp, Rice-leaf.webp, Rice-small.webp, Rice.webp, Squash-leaf.webp, Squash-small.webp, Squash.webp, Strawberry-leaf.webp, Strawberry-small.webp, Strawberry.webp, Tomato-leaf.webp, Tomato-small.webp, Tomato.webp
- `app/scripts/`: plants.mjs
- `app/src/`: fonts.css, strings-new.ts, ui.tsx
- `app/src/lib/`: botany.ts, chain.ts, framing.ts, replaced.ts
- `app/src/screens/`: Camera.tsx, Compare.tsx, Explore.tsx
- `docs/redesign-4.0/`: BOTANY.md, BUILD.md, CAMERA-RESULT.md, COVERAGE.md, LICENCES.md, TRANSLATION-REVIEW.md, coverage.py, report.py
- `docs/redesign-4.0/before-after/`: app-computer.jpg, app-dark.jpg, app-light.jpg, website-computer.jpg, website-phone.jpg
- `site/fonts/`: devanagari.woff2, kannada.woff2, latin.woff2, tamil.woff2, telugu.woff2

**Changed (77)**

- `./`: README.md
- `app/`: .env.android, index.html, package-lock.json, package.json, tsconfig.json, vite.config.ts
- `app/android/app/`: build.gradle
- `app/android/app/src/main/`: AndroidManifest.xml
- `app/android/app/src/main/java/com/cropdisease/detector/`: MainActivity.java
- `app/android/app/src/main/res/values/`: styles.xml
- `app/e2e/`: fonts.mjs, look.mjs, run.mjs, site-shots.mjs, site.mjs
- `app/scripts/`: site.mjs
- `app/src/`: App.tsx, app.css, content.test.ts, main.tsx, motion.tsx, strings.ts, theme.ts
- `app/src/lib/`: engine.ts, platform.ts, store.ts, weather.ts
- `app/src/screens/`: Cropper.tsx, Guide.tsx, History.tsx, Home.tsx, Many.tsx, Plan.tsx, Plant.tsx, Result.tsx, Scan.tsx, Settings.tsx, Tips.tsx, Weather.tsx, Welcome.tsx
- `site/`: DESIGN.md, TRANSLATION-REVIEW.md, main.js, style.css, template.html
- `site/img/screens/`: en-1.webp, en-2.webp, en-3.webp, en-4.webp, hi-1.webp, hi-2.webp, hi-3.webp, hi-4.webp, kn-1.webp, kn-2.webp, kn-3.webp, kn-4.webp, ta-1.webp, ta-2.webp, ta-3.webp, ta-4.webp, te-1.webp, te-2.webp, te-3.webp, te-4.webp
- `site/lang/`: en.json, hi.json, kn.json, ta.json, te.json
- `site/pages/`: accuracy.html, crops.html, get.html, help.html, home.html, how.html

**Removed (34)**

- `app/public/crops/`: Apple.svg, Cherryincludingsour.svg, Cornmaize.svg, Cotton.svg, Grape.svg, Orange.svg, Peach.svg, Pepperbell.svg, Potato.svg, Rice.svg, Squash.svg, Strawberry.svg, Tomato.svg
- `app/public/hero/`: spots.webp, veins.webp
- `app/public/plant/`: 0.webp, 1.webp, 2.webp, 3.webp
- `app/scripts/`: crop-icons.mjs
- `app/src/lib/`: plant.ts
- `site/img/crops/`: Apple.svg, Cherryincludingsour.svg, Cornmaize.svg, Cotton.svg, Grape.svg, Orange.svg, Peach.svg, Pepperbell.svg, Potato.svg, Rice.svg, Squash.svg, Strawberry.svg, Tomato.svg
