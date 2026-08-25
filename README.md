# Crop Disease Detector 🌱

A multimodal agricultural decision-support tool: a farmer photographs (or describes by voice) a crop leaf, a ResNet-50 CNN identifies the likely disease, a rule-based system assigns severity, and a retrieval-augmented pipeline drafts treatment guidance grounded in real ICAR/FAO agricultural documents — in English, Hindi, Telugu, Tamil, or Kannada.

> **This system is a decision-support tool, not a substitute for a qualified agricultural professional.** It is explicitly designed to refuse a diagnosis or treatment recommendation rather than guess when the evidence is insufficient — see "Safety design" below. Always confirm serious or uncertain cases with a local agriculture officer or Krishi Vigyan Kendra (KVK).

## System architecture

```
Farmer
  │
  ├─ Photo ──────────────► Image Quality Gate ──► ResNet-50 CNN ──► Confidence/OOD Gate
  │                         (blur/exposure/           (38 classes,        (max-softmax +
  │                          resolution/leaf            14 crops)          margin + entropy;
  │                          heuristic)                                   refuses rather
  │                                                                        than guesses)
  └─ Voice ──────────────► Whisper (auto language detection) ─────────────────┘
                                                        │
                                            Rule-based Severity Classifier
                                            (mild / moderate / critical / unknown —
                                             a neural model can never downgrade a
                                             hard-coded CRITICAL disease)
                                                        │
                                        FAISS retrieval over 10 ICAR/FAO PDFs
                                                        │
                                        Groq LLM (context-grounded treatment text)
                                                        │
                                        Translation (pesticide names/dosages protected)
                                                        │
                                                  gTTS audio + farmer response
```

FastAPI backend (`backend/`) + Streamlit frontend (`frontend/streamlit_app.py`). Endpoints: `/diagnose`, `/diagnose-voice`, `/diseases`, `/sources`, `/health`.

## Safety design (Phase 2 of the ongoing upgrade)

The core product principle: **do not turn uncertainty into confidence.**

- **Image quality gate** (`backend/image_quality.py`) — rejects photos that are too blurry, too dark/bright, too low-resolution, or don't contain plant-like colour at all, *before* presenting any diagnosis. This is a lightweight heuristic (Laplacian-variance blur, brightness, a green-hue-band leaf proxy) — it is **not** a trained leaf/crop detector, and is not validated against real farmer photos yet.
- **Confidence/OOD gate** (`backend/ood_detection.py`) — even when the CNN produces an output, the system checks raw top-1 confidence, the margin between the top two predictions, and the entropy of the full 38-class distribution. If any of these look untrustworthy, the result is `status: "unknown"` with a message asking for another photo or a KVK referral — **never** the nearest guessed class. This is the Maximum-Softmax-Probability baseline (Hendrycks & Gimpel), a practical proxy appropriate to a single-model deployment, not a trained OOD detector.
- **No confidence inflation** — the `confidence` field is raw CNN softmax output. `calibrated_confidence` is always `null` until a real temperature-scaling calibration pass is done against the validation set (not yet implemented — see Limitations).
- **Severity stays rule-based** — `backend/severity_classifier.py` is a deterministic lookup table, deliberately not a second neural model, so a CRITICAL disease can never be silently downgraded by a probabilistic system.
- **Treatment stays evidence-grounded** — the LLM is instructed to answer only from retrieved ICAR/FAO passages and never invent a pesticide or dosage; healthy-plant cases never get pesticide advice at all.
- **Upload limits** — 10MB image / 25MB audio caps to prevent unbounded uploads.

## Known limitations (honestly, not just what's on the roadmap)

- Confidence is **not calibrated**. Temperature scaling against the validation set is a concrete next step, not yet done.
- The 99.8% validation accuracy figure is on PlantVillage's own held-out split — **it has not been benchmarked against real-world farmer photos**, which differ substantially in lighting, background, and camera quality. Treat it as an upper bound, not a real-world guarantee.
- The leaf/crop "presence" check is a colour heuristic, not a trained detector — it will miss some non-plant images and may occasionally flag a real, heavily-diseased leaf.
- Groq's currently available models do not include a vision-capable one, so the "visual explanation" (XAI) feature has nothing to call right now and returns no explanation (it fails gracefully rather than crashing).
- RAG retrieval has no reranking or evidence-confidence threshold yet — a weak retrieval can still reach the LLM. Claim-level verification of the LLM's output against the retrieved text is not yet implemented. Both are the next planned phase.
- There is a real, if still partial, automated test suite under `backend/tests/` (`pytest`) — most of the codebase still relies on manually-run smoke scripts (`test_*.py` at the repo root), not real assertions.

## 🎯 Model Performance
 
- **Architecture**: ResNet-50 (pretrained on ImageNet)
- **Best Validation Accuracy**: Check `logs/training_log.json`
- **Training Dataset**: PlantVillage (38 classes)
- **Fine-tuning Strategy**: Layers 3, 4, and classifier
 
## 📊 Dataset
 
- **Source**: [PlantVillage Dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)
- **Classes**: 38 plant disease categories
- **Split**: 70% train, 20% validation, 10% test
- **Preprocessing**: ImageNet normalization
 
## 🏗️ Architecture Details
 
```
ResNet-50 (Pretrained on ImageNet)
├── Frozen: conv1, bn1, layer1, layer2
├── Fine-tuned: layer3, layer4
└── Classifier: Dropout(0.3) + Linear(2048 → 38)
```
 
## 📈 Training Configuration
 
- **Epochs**: 15
- **Optimizer**: Adam (lr=0.001)
- **Scheduler**: StepLR (step_size=7, gamma=0.1)
- **Batch Size**: 32
- **Data Augmentation**:
  - Random horizontal flip (50%)
  - Random vertical flip (30%)
  - Random rotation (±30°)
  - Color jitter
  - Random crop
 
## 📁 Project Structure
 
```
crop-disease-detector/
├── backend/                # FastAPI app + ML/RAG pipeline
│   ├── main.py              # 5 endpoints, model lifecycle
│   ├── multimodal_pipeline.py  # orchestrates CNN -> severity -> RAG -> translation
│   ├── predict.py            # ResNet-50 inference
│   ├── image_quality.py      # Phase 2: pre-CNN photo quality gate
│   ├── ood_detection.py      # Phase 2: confidence/OOD "unknown" gate
│   ├── severity_classifier.py, treatment_pipeline.py, translate.py, voice_handler.py
│   └── tests/                # pytest suite (currently covers image_quality/ood_detection)
├── frontend/
│   └── streamlit_app.py     # farmer-facing UI
├── data/
│   ├── agri_pdfs/           # 10 ICAR/FAO source documents
│   ├── processed/{train,val,test}/
│   └── class_names.json
├── vectorstore/             # FAISS index built from data/agri_pdfs
├── models/best_model.pth
├── logs/{training_log.json, training_curves.png}
└── README.md
```
 
## 🚀 Quick Start

### Running the full app

```bash
# Backend (from crop-disease-detector/)
uvicorn backend.main:app --reload --port 8001

# Frontend (separate terminal)
streamlit run frontend/streamlit_app.py
```
Requires a `.env` file with `GROQ_API_KEY=...` (see `requirements.txt` for dependencies).

### Running tests

```bash
pytest backend/tests/ -v
```

### Training (Google Colab)
 
1. Clone repository:
```python
!git clone https://github.com/karthik-the-legend/crop-disease-detector.git
%cd crop-disease-detector
```
 
2. Download dataset and train (see notebook cells)
 
### Inference
 
```python
import torch
from torchvision import models, transforms
from PIL import Image
 
# Load model
checkpoint = torch.load('models/best_model.pth')
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(2048, 38)
)
model.load_state_dict(checkpoint['model_state'])
model.eval()
 
# Preprocess image
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
 
# Predict
image = Image.open('path/to/image.jpg')
input_tensor = transform(image).unsqueeze(0)
with torch.no_grad():
    output = model(input_tensor)
    pred_class = output.argmax(1).item()
    
print(f"Predicted: {checkpoint['class_names'][pred_class]}")
```
 
## 📊 Results
 
Training curves and detailed metrics available in `logs/training_log.json`
 
## 🛠️ Requirements
 
```
torch>=2.0.0
torchvision>=0.15.0
tqdm
matplotlib
PIL
```
 
## 📝 License
 
MIT License
 
## 👤 Author
 
**Karthik**
- GitHub: [@karthik-the-legend](https://github.com/karthik-the-legend)
 
---
*Trained on Google Colab with GPU acceleration*
