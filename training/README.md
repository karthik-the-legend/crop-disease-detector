# On-device model

Trains the small model the app runs offline (`app/public/model/`).

| Step | Command |
|---|---|
| 0. Fetch PlantDoc | `python training/fetch_plantdoc.py` |
| 1. Build the image cache | `python training/build_cache.py` |
| 2. Train | `python training/train.py` |
| 3. Export + measure | `python training/export.py` |
| 4. Example photos | `python training/pick_refs.py`, check `refs.png`, then `python training/make_images.py refs` |

Data lives in `../field-data` (override with `FIELD_DATA`), PlantVillage in
`../crop-disease-detector/data` (override with `PV_DATA`). Sources and licences:

- PlantDoc field photos, CC BY 4.0 — github.com/pratikkayal/PlantDoc-Dataset
- Rice Leaf Disease Image Samples (Sethy et al.), CC BY 4.0 — doi 10.17632/fwcj7stb8r.2
- SAR-CLD-2024 cotton leaves, Bangladesh (Bishshash et al., 2024), CC BY 4.0 — doi 10.17632/b3jy2p6k8w.2
  (both read from the Project-AgML copies on Hugging Face)
- PlantVillage (Hughes & Salathé, 2015)

PlantDoc's official test folder is never used for training, model selection or
calibration. It is the number to quote for real field photos.
