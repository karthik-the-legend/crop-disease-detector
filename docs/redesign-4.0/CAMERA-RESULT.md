# Camera and result pass

## What was found, and what was done

| Found on the real screens | Done |
|---|---|
| The camera hint lay over the picture | It has its own place under the picture, with three signs: light, leaf, sharpness |
| The frame did not show where the leaf goes | The outside is dimmed, a dashed leaf shows the place, corners turn green when the photo test passes |
| Nothing said that the leaf was too small | "Move closer" when under 20 % of the frame has a leaf colour |
| No spoken help on the camera | "Voice help": off until asked for, remembered, says a hint once when it has stayed true for a moment |
| Faults were told only after pressing Check | The framing screen runs the same photo test as soon as the photo is placed |
| Zoom slider and "Take another photo" hidden behind the tabs | Tabs step aside while a leaf is framed; every control is in view |
| An unreadable file was explained at the top of a scrolled page | The message now stands beside the buttons |
| The first step was below the first screen of a result | Photo, example, name, urgency, match, Listen, Compare and step 1 come first |
| Listen read the disease name as a fact | It now starts with "Possible problem", then the match words and "A photo check can be wrong" |
| After adding leaves, "Where it looked" could belong to another answer | It is offered only if the map explains the answer on screen |
| No comparison for "not sure" | Compare opens with each candidate the app lists |

## Limits, stated plainly

- The camera does **not** look for disease or find a leaf's outline. The signs are measurements of light, leaf-like colour and sharpness in the frame.
- "Move closer" is advice and never refuses a photo. On 978 stored close-up photos, 0 to 10 % per crop fell under the limit, most often Peach (10 %), Tomato (7 %) and Apple (6 %). A wide view of a green field passes, because everything in it is green.
- "Where it looked" is the model's attention. The screen says it does not prove where the disease is, and no share of damaged leaf is shown anywhere.
- Voice needs a voice for the language on the phone. If there is none the app says so.

## Not changed

`decide.ts`, `diseases.ts`, `actions.ts`, `worker.ts`, `meta.json` and `leaf.onnx` are locked by checksum in `app/src/content.test.ts`.

## Tests

| Command (in `app/`) | What it proves |
|---|---|
| `node e2e/run.mjs flow-en` (`-hi -te -ta -kn`) | Real field photos through the whole way: disease, likely, healthy, not sure, wrong crop |
| `node e2e/run.mjs hints` | Live hints with a real leaf photo before a pretend camera: good, far, dark, blurred |
| `node e2e/run.mjs faults` | Bright, blurred, no leaf, PDF, empty and cut-off files, checker that cannot load |
| `node e2e/results.mjs` | All saved answers in five languages against the app's own data |
| `node e2e/model.mjs` | Every example photo gives the same answer as version 3.1 |

These run in a desktop browser. They are not a test on a real phone.
