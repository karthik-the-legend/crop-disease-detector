# Build and install (4.0)

Built and tested with Node 26. The Android file also needs JDK 17 and the Android SDK. Tests need Microsoft Edge.

```bash
cd app
npm ci
npm run dev          # http://localhost:5188
npm test             # content, rules and the model file's fingerprint
npm run build        # app/dist
npm run e2e          # real-browser tests; add a name to run one group: node e2e/run.mjs phone
npm run e2e:model    # 45 photos must get exactly the saved answers
```

**Android**

```bash
cd app
npm run android                       # copies the app into app/android
cd android && ./gradlew assembleDebug # app/build/outputs/apk/debug/app-debug.apk
cd .. && npm run build                # put the web build back
```

To install, copy the APK to the phone and open it. Version 4.0 replaces 3.1 and keeps saved checks as long as both files were signed with the same key.

**Website**

```bash
cd app
node e2e/site-shots.mjs     # real app screens for the website; add en,hi to do only those languages
npm run site                # site/dist, with the app and the newest APK inside
npm run site:test
```

Upload `site/dist` to any static host over HTTPS.

**Pictures and plants**

```bash
cd app
node scripts/plants.mjs                       # still pictures of all plants
node e2e/pictures.mjs en-light                # app screens; also en-dark, ta-light, computer, site-phone, site-computer
python ../docs/redesign-4.0/coverage.py <old.zip> e2e/shots/after
```

**Go back to 3.1:** `git checkout before-redesign-4`

## Smoothness

`node e2e/lag.mjs [dist folder] [slowdown]`, from `app/`, reports how long the screen could not answer a finger on Home, tab taps, photo dragging, the camera and the 3D plant.
