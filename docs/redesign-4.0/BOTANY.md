# The plants: how they were drawn and checked (4.0)

All 13 crops in `app/src/lib/botany.ts` (`KINDS`) are the crops the app offers. Each has its own plant, its own leaf and its own small picture. A test fails if a crop has none.

**Nothing is downloaded and no outside model, picture or texture is used.** The code draws the leaf surface, builds the plant and lights it. The still pictures are made by the same code.

## References

Leaf outlines were drawn by eye from photos of real leaves already used by this project:

| Crop | Photos looked at |
|---|---|
| Tomato, potato, maize, capsicum, grape, apple, strawberry, peach, cherry | Healthy leaves, PlantVillage |
| Orange, squash | PlantVillage has no healthy ones, so only the **outline** was taken from leaves with greening and powdery mildew |
| Cotton | Healthy leaf, SAR-CLD-2024 (CC BY 4.0) |
| Rice | Drawn from general knowledge of the plant; no whole healthy leaf photo was at hand |

What a leaf photo cannot show was checked against published descriptions:

| Fact used | Source |
|---|---|
| Maize: leaves in two rows, cobs in the middle of the stem, tassel on top | [Earth@Home, maize morphology](https://evolution.earthathome.org/grasses/andropogoneae/maize-morphology/) |
| Cotton: heart-shaped, weakly 3 to 5 lobed, pointed lobes, long stalks | [eFloraMEX](https://efloramex.ib.unam.mx/cdm_dataportal/taxon/4e3a8a62-c93d-4742-9f30-4f0d2f8b008e) |
| Squash: long leaf stalks above the fruit | [Kew](https://powo.science.kew.org/taxon/urn:lsid:ipni.org:names:292416-1/general-information) |
| Squash: yellow, five-part, funnel-shaped flowers | [NC State Extension](https://plants.ces.ncsu.edu/plants/all/cucurbita-pepo/) |
| Potato: large leaflets with much smaller ones between them | [UW–Stevens Point](https://www4.uwsp.edu/biology/courses/plantID/128-Solanum_tuberosum.htm) |
| Potato: white to purple flowers, large yellow anthers | [NParks](https://www.nparks.gov.sg/florafaunaweb/flora/6/4/6493) |

These sources were read as search summaries, not in full. **No botanist has checked the drawings.** Sizes are not to scale between crops, and fruit is drawn a little large so that it can be recognised.

## Rules kept

- Only healthy plants are drawn. No disease and no course of a disease.
- Close-up leaves have almost no cast shadow, because dark blotches could be taken for a disease.
- Every drawing says "A drawing of a healthy plant, not a photo". Beside it the leaf view shows the app's real example photos.
- A farmer's own photo is never touched by this code.

## Movement

- The wind bends the shape itself (vertex shader). Stems do not move at the soil, and cut branches do not move at the cut end.
- Each leaf bends from its own stalk, more towards the tip, in its own time. Fruit swings from where it hangs.
- Home shows the still picture, which sways for 9 seconds and rests. Since 4.0.1 the 3D plant is no longer built there: it froze slow phones for seconds. In the viewer it rests 14 seconds after the last touch, and has its own on/off button.
- "Less motion" (phone or app setting) starts with everything still.

## Care for the phone

- The 3D code loads only in the viewer. Lists use small still pictures.
- The 3D plant is shaped in a worker (`src/lib/grow.ts`), and the graphics driver gets ready in the background (`prepare`), so the screen keeps answering the finger. The breeze stops while the leaf model works. Home and the camera screen have no 3D.
- If frames come slowly, the drawing first gets smaller, then loses its cast shadows, then its breeze.
- No WebGL, lost WebGL, data saver on Home: the still picture stays.
