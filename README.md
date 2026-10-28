# Farmer's Friend — Paddy Check

Rice leaf disease detection for farmers in Bangladesh. Upload one photo of a paddy leaf and Paddy Check tells you whether it is a paddy leaf, which of 8 conditions it most likely has, **where** on the leaf the problem is, and which reference leaves look most like yours.

- **Backend:** FastAPI + PyTorch (3-model CNN ensemble, Grad-CAM, feature-vector similarity search, feedback logging)
- **Frontend:** React 18 + Vite + React Router (no sign-up, works on a phone)

---

## Features

| Feature | What it does |
|---|---|
| **Paddy gatekeeper** | A MobileNetV3-Small model (224×224) checks that the photo is a paddy leaf. Below 0.85 confidence the image is treated as not paddy. |
| **Disease classification** | Soft-voting ensemble of ConvNeXt-Tiny, EfficientNet-B3 and ResNet-50 at 384×384, with horizontal-flip test-time augmentation. |
| **8 supported conditions** | Bacterial Leaf Blight, Bacterial Leaf Streak, Blast, Brown Spot, Sheath Blight, Tungro, False Smut and Healthy Leaf. |
| **Healthy decision** | A leaf is called healthy when the ensemble's P(normal) is at least 0.28. |
| **Top-3 candidates and model votes** | Shows the three most likely diseases and what each model in the ensemble voted. |
| **Spot localization** | Grad-CAM heatmap, lesion mask and boxed spots, with per-spot area, perimeter-to-area, darkness and elongation, plus a total damage estimate. |
| **Similar leaves** | The top 5 visually similar leaves from a reference gallery, found by cosine similarity on 768-d ConvNeXt feature vectors. |
| **Feedback loop** | Users type the real disease after a result. Predictions, images and feedback are logged so accuracy can be measured. |
| **Paste / drag-and-drop / upload** | Images can be pasted with Ctrl+V, dropped on the upload card, or picked from files. |
| **Disease guide** | Pages for the Viral, Bacterial, Fungal and Normal groups with signs and common examples. |
| **Animated Bangladesh map** | Home page hero map with paddy grains and plants. |
| **Test-result charts** | Boxplot and heatmap of model results with a click-to-enlarge lightbox. |
| **Server status** | The Classify page shows whether the backend is online (checks `/api/health`). |

---

## How it works

```
photo
  │
  ▼
POST /api/predict
  │
  ├─► Paddy detector (MobileNetV3-Small, 224×224)
  │       not paddy and PREDICT_EVEN_IF_NOT_PADDY = False → stop with a message
  │
  ├─► Similarity engine (ConvNeXt-Tiny features, 768-d) → top 5 reference leaves
  │
  ├─► Disease ensemble (ConvNeXt-Tiny + EfficientNet-B3 + ResNet-50, 384×384)
  │       P(normal) ≥ 0.28 → "Healthy Leaf"
  │       otherwise → best of the 7 supported disease classes
  │
  ├─► Grad-CAM localization (ResNet-50, last block) → heatmap, lesion mask, boxed spots
  │       (diseased leaves only)
  │
  └─► Log prediction → returns prediction_id (used later by /api/feedback)
```

**Details that matter**

- The ensemble models are trained on 13 classes. Only 8 are returned to the user (`SUBCLASS_KEEP_CLASSES`). The 5 others (bacterial panicle blight, downy mildew, leaf scald, narrow brown spot, other) can never be the final answer. They only take probability away from the 8 supported ones.
- Each disease maps to a pathogen group: bacterial (Bacterial Leaf Blight, Bacterial Leaf Streak), fungal (Blast, Brown Spot, Sheath Blight, False Smut), viral (Tungro), or normal.
- `PREDICT_EVEN_IF_NOT_PADDY = True` (current default) still runs the disease model on non-paddy photos, and the UI marks the result as unreliable. Set it to `False` to stop at the gatekeeper.
- Lesion extraction masks the plant with an Excess-Green index, then grid-searches the Grad-CAM threshold and minimum spot area to pick the segmentation that best fits a plausible damage range. If nothing fits, it falls back to threshold 0.45 and minimum area 50.
- Grad-CAM needs a forward and backward pass on the shared model. Heavily concurrent requests or several workers could interfere with each other's gradients; add a lock around `localize_disease` if that becomes a real scenario.
- All models load at server startup, so a missing or wrong weight file fails immediately on launch.

---

## Project structure

```
Farmer-s-Friend/
├── requirements.txt
├── Backend/
│   ├── main.py                    # FastAPI app, CORS, serves Frontend/dist if built
│   ├── config.py                  # model paths, classes, thresholds, CORS origins
│   ├── routers/
│   │   ├── predict.py             # POST /api/predict
│   │   └── feedback.py            # POST /api/feedback
│   ├── schemas/predict.py         # Pydantic response models
│   ├── ml/
│   │   ├── pipeline.py            # orchestrates the whole prediction
│   │   ├── paddy_detector.py      # paddy / not-paddy gatekeeper
│   │   ├── subclass_classifier.py # 3-model ensemble (SubClassEnsemble)
│   │   ├── feature_extractor.py   # ConvNeXt embeddings + SimilarityEngine
│   │   ├── spot_detector.py       # Grad-CAM, lesion mask, spot metrics
│   │   └── disease_classifier.py  # older classifier, not used by the pipeline
│   ├── utils/
│   │   ├── image_utils.py         # bytes → PIL, shared transforms
│   │   └── prediction_log.py      # JSONL prediction + feedback log
│   ├── scripts/accuracy_report.py # accuracy from logged feedback
│   ├── models/                    # weights go here (*.pth is git-ignored)
│   │   ├── paddy_or_not/
│   │   └── disease_classify/
│   └── data/
│       ├── manifest.example.csv   # format of the reference gallery manifest
│       └── prediction_log.jsonl   # prediction + feedback log
└── Frontend/
    ├── index.html
    ├── vite.config.js             # dev server on port 5173
    ├── .env.production            # empty VITE_API_BASE_URL (same-origin API)
    ├── public/
    │   ├── map-source.html        # map data for the animated Bangladesh map
    │   └── assets/images/         # photos and result charts
    └── src/
        ├── main.jsx, App.jsx      # entry and routes
        ├── config.js              # API base URL
        ├── lib/api.js             # fetch helpers (health, predict, feedback)
        ├── data/diseases.js       # disease group content (see "Known issues")
        ├── hooks/                 # useClassifier, usePasteImage, useServerStatus
        ├── pages/                 # HomePage, ClassifyPage, DiseasePage
        ├── components/
        │   ├── home/              # Hero, BangladeshMap, DiseaseExplorer, FeatureCards, HowItWorks, AboutSection, EvidenceCharts, CtaBand
        │   ├── classify/          # UploadCard, DropZone, ResultCard, TopCandidates, LocalizationSection, SimilarSection, FeedbackBox, SupportedConditions, ServerStatus…
        │   ├── disease/           # DiseaseHero, FactsGrid, DiseaseCard, OtherGroups
        │   ├── layout/            # Navbar, Footer, Layout, ScrollProgress
        │   └── common/            # Button, Logo, Lightbox, Reveal, SafeImage, SectionHeading
        ├── cursor-glow.js, hero-words.js   # small visual effects
        └── styles/                # globals, layout, home, classify, disease
```

---

## Getting started

### Prerequisites

- Python 3.11 or newer (the pinned versions in `requirements.txt`, such as NumPy 2.5, need it)
- Node.js 18 or newer
- The trained model weights (see below). They are git-ignored, so a fresh clone will not start without them.

### 1. Backend

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt

cd Backend
uvicorn main:app --reload
```

Run `uvicorn` from inside `Backend/`, because the code imports `config` and `routers` directly.

- API: http://127.0.0.1:8000
- Interactive docs: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/api/health

### 2. Model weights

Place these files under `Backend/models/` (paths come from `config.py`):

```
Backend/models/
├── paddy_or_not/
│   └── best_mobilenet_v3_small.pth
└── disease_classify/
    ├── ConvNeXt-Tiny_adapted.pth
    ├── EfficientNet-B3_adapted.pth
    └── ResNet-50_adapted.pth
```

Class order of the 13-class checkpoints must match `SUBCLASS_CLASSES` in `config.py`:

`bacterial_leaf_blight, bacterial_leaf_streak, bacterial_panicle_blight, blast, brown_spot, downy_mildew, false_smut, leaf_scald, narrow_brown_spot, normal, sheath_blight, tungro, other`

A checkpoint can be a plain state dict or a dict with the weights under the key `state`.

### 3. Reference gallery (similar leaves)

1. Put reference leaf photos in `Backend/data/reference_images/`.
2. Create `Backend/data/reference_images/manifest.csv` in the format of `Backend/data/manifest.example.csv`:

   ```csv
   image_path,label
   data/reference_images/bact_001.jpg,bacterial
   data/reference_images/fung_001.jpg,fungal
   ```

   `image_path` is relative to the folder you start `uvicorn` from (`Backend/`).
3. Start the server. The first run vectorizes the gallery and caches it to `Backend/data/reference_embeddings.npz`; later runs load the cache. **Delete the `.npz` file whenever you change the gallery** so it is rebuilt.

With no manifest, the similar-leaves section is simply empty.

Thumbnails are requested from `/static/reference/<filename>` (`REFERENCE_IMAGE_URL_PREFIX` in `config.py`). `main.py` does not mount that path yet, so add this before the frontend-serving block, otherwise thumbnails return 404:

```python
from fastapi.staticfiles import StaticFiles
app.mount("/static/reference", StaticFiles(directory=config.REFERENCE_GALLERY_DIR), name="reference")
```

### 4. Frontend

```bash
cd Frontend
npm install
npm run dev
```

Opens at http://localhost:5173. The API address comes from `VITE_API_BASE_URL` and defaults to `http://127.0.0.1:8000`.

### 5. Single-server production build

```bash
cd Frontend
npm run build
```

When `Frontend/dist` exists, `main.py` serves it at `/` (with SPA fallback to `index.html`), so one `uvicorn` process serves both the app and the API. `Frontend/.env.production` sets `VITE_API_BASE_URL` to an empty string so the built app calls the API on the same origin.

---

## API

### `GET /api/health`

```json
{ "status": "ok" }
```

### `POST /api/predict`

`multipart/form-data` with one field, `file`. Accepts JPG, PNG or WEBP up to 10 MB. Returns `400` for the wrong type, an empty file or an oversized file, and `500` if processing fails.

```bash
curl -X POST http://127.0.0.1:8000/api/predict -F "file=@leaf.jpg"
```

Response (shape):

```json
{
  "prediction_id": "a1b2c3d4e5f6",
  "is_paddy": true,
  "paddy_confidence": 0.98,
  "disease": "blast",
  "disease_label": "Blast",
  "disease_confidence": 0.91,
  "sub_class": {
    "key": "blast",
    "label": "Blast",
    "confidence": 0.91,
    "group": "fungal",
    "group_label": "Fungal infection",
    "top3": [{ "key": "blast", "label": "Blast", "confidence": 0.91 }],
    "model_votes": { "convnext_tiny": "blast", "efficientnet_b3": "blast", "resnet50": "brown_spot" }
  },
  "consistency": null,
  "final": {
    "source": "sub",
    "key": "blast",
    "label": "Blast",
    "group": "fungal",
    "group_label": "Fungal infection",
    "confidence": 0.91
  },
  "similar_images": [
    { "image_url": "/static/reference/fung_001.jpg", "label": "fungal", "similarity": 0.8734 }
  ],
  "localization": {
    "annotated_image_base64": "...",
    "heatmap_overlay_base64": "...",
    "lesion_mask_base64": "...",
    "spots": [
      {
        "spot_id": 1,
        "area_ratio_pct": 2.4,
        "perimeter_to_area": 0.21,
        "necrosis_intensity": 118.5,
        "elongation": 1.8,
        "box": { "x": 120, "y": 80, "w": 42, "h": 30 }
      }
    ],
    "total_damage_pct": 7.2,
    "tuned_params": { "thresh": 0.45, "min_area": 50 }
  }
}
```

Other cases:

- **Healthy leaf:** `disease`, `sub_class`, `final` and `localization` are `null`, `disease_label` is `"Healthy Leaf"` and `disease_confidence` is P(normal).
- **Not paddy** (only when `PREDICT_EVEN_IF_NOT_PADDY = False`): `is_paddy` is `false` and everything disease-related is `null`.

### `POST /api/feedback`

```json
{ "prediction_id": "a1b2c3d4e5f6", "actual_text": "brown spot" }
```

Returns `{ "saved": true, "actual_key": "brown_spot" }`, or `400` if `actual_text` is empty. The text is normalized (lowercased, spaces to underscores). `healthy`, `normal`, `no_disease`, `sustho` and `thik` all map to `normal`; `other`, `others`, `unlisted` and `unknown` map to `other`.

---

## Frontend routes

| Route | Page |
|---|---|
| `/` | Home: hero with animated map, disease guide, features, how it works, about, test-result charts |
| `/classify` | Upload a leaf and see the result, candidates, spots, similar leaves and the feedback box |
| `/viral`, `/bacterial`, `/fungal`, `/normal` | Disease group pages with signs and common examples |

Any other path redirects to `/`.

---

## Configuration

Everything tunable lives in `Backend/config.py`:

| Setting | Default | Meaning |
|---|---|---|
| `PADDY_CONFIDENCE_THRESHOLD` | `0.85` | Minimum probability for the paddy / not-paddy decision. Below it, the image is treated as not paddy. |
| `HEALTHY_THRESHOLD` | `0.28` | If P(normal) reaches this, the leaf is called healthy. |
| `DISEASE_MIN_CONFIDENCE` | `0.50` | Below this, the pipeline treats the result as low confidence. |
| `SUBCLASS_TTA_FLIP` | `True` | Average predictions over the image and its horizontal flip. |
| `SUBCLASS_CAM_ARCH` | `"resnet50"` | Which ensemble member Grad-CAM runs on. |
| `SUBCLASS_KEEP_CLASSES` | the 8 supported classes | Classes allowed as the final answer. |
| `SIMILARITY_TOP_K` | `5` | Number of similar leaves returned. |
| `PREDICT_EVEN_IF_NOT_PADDY` | `True` | Run the disease model even when the gatekeeper says not paddy. |
| `ALLOWED_ORIGINS` | localhost `5173` / `5500` and `null` | CORS origins. **Add your deployed frontend URL here** if it is hosted separately from the API. |

The models run on CUDA if available, otherwise on CPU.

---

## Measuring accuracy from feedback

Every prediction is appended to `Backend/data/prediction_log.jsonl` and its image saved to `Backend/data/logged_images/`. When a user submits the real disease, a feedback record with the same `prediction_id` is added. To summarize:

```bash
cd Backend
python scripts/accuracy_report.py
```

It prints overall accuracy, per-class accuracy and the list of wrong predictions with their confidence.

---

## Known issues

These come from reading the code and are worth fixing:

1. **`Frontend/src/data/diseases.js` is not in the repo.** `App.jsx`, `DiseaseExplorer.jsx` and `OtherGroups.jsx` import it, but `.gitignore` contains the line `data`, which also ignores `Frontend/src/data/`. A fresh clone cannot build the frontend. Change that line to `/Backend/data/` (or `Backend/data/*.npz` and `Backend/data/logged_images/`) and commit the file.
2. **`message` is not returned.** The pipeline builds a `message` (for example the out-of-scope text), but `PredictionResponse` has no `message` field, so FastAPI drops it. Add `message: Optional[str] = None` to the schema if the UI should show it.
3. **No "unlisted" result.** The decision step only picks among the 8 supported classes, so a leaf with some other disease is labelled as the closest supported one. The `is_out_of_scope` flag is computed but not returned, and `DISEASE_MIN_CONFIDENCE` only affects the (currently dropped) message.
4. **Reference thumbnails need a mount** (see step 3 above).
5. **Sensitive files in git:** `Backend/data/prediction_log.jsonl` is tracked and holds real prediction records, and `.gitignore` lists `.env.production` even though the file is committed.

---

## Tech stack

**Backend:** Python, FastAPI, Uvicorn, PyTorch, TorchVision, OpenCV, NumPy, Pillow, Pydantic

**Frontend:** React 18, React Router 6, Vite 5, plain CSS, HTML canvas
