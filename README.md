# TorchXRayVision Flask Demo

Minimal Flask UI + REST API to run pretrained TorchXRayVision models on chest X-ray images.

## Features
- Upload JPG/PNG/DICOM
- DICOM de-identification
- Preprocessing (resize → normalize)
- Inference with densenet121-res224-all
- Grad-CAM heatmap generation
- Browser UI
- JSON API

## Run
```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app/app.py
