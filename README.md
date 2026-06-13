# Morphed Image Detection Using GAN

## Overview

Face morphing attacks and AI-generated facial manipulations are becoming a real threat to biometric authentication systems, digital identity platforms, and online security infrastructure. As these techniques grow more sophisticated, the ability to automatically detect tampered facial images becomes critical.

This project tackles that problem head-on. It's a deep learning system built with PyTorch that can identify whether a facial image is genuine or has been morphed or manipulated using GAN-based techniques. The system is wrapped in a clean, lightweight FastAPI REST API so it can be integrated into any real-world pipeline with minimal friction — just upload an image and get an instant verdict.

## Features

- Detects morphed and AI-manipulated facial images with high confidence
- Deep learning model built using PyTorch and CNNs
- FastAPI backend for real-time inference
- Simple REST API with Swagger and ReDoc documentation
- Supports multiple image formats (JPG, JPEG, PNG)
- Pre-trained model included — no training required to get started
- Easy local deployment via Uvicorn
- Designed for extensibility and future improvements

## Project Structure

```
GAN_Image_Morph_Detection/
│
├── app.py                  # FastAPI application entry point
├── main.py                 # Model training script
├── requirements.txt        # Python dependencies
│
├── models/
│   └── detector_best.pth   # Pre-trained model weights
│
├── static/                 # Static assets
├── templates/              # HTML templates (if any)
├── uploads/                # Temporary upload directory
│
└── README.md
```

## Technologies Used

- **Python** — core language
- **PyTorch** — deep learning framework
- **TorchVision** — image preprocessing and model utilities
- **FastAPI** — API framework
- **Uvicorn** — ASGI server
- **OpenCV** — image processing
- **Pillow** — image I/O
- **NumPy** — numerical operations

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/satyaganesh35/morphed-image-detection-using-GAN.git
cd morphed-image-detection-using-GAN
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Virtual Environment

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

## Running the API

Start the server using either of the following:

```bash
python app.py
```

or

```bash
uvicorn app:app --reload
```

The server will be live at `http://127.0.0.1:8000`

## API Documentation

FastAPI auto-generates interactive docs at:

- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`

## API Reference

### `POST /predict`

Upload a facial image to get a prediction.

**Accepted formats:** `.jpg`, `.jpeg`, `.png`

**Response — Morphed image:**
```json
{
  "prediction": "Morph",
  "confidence": 0.94
}
```

**Response — Genuine image:**
```json
{
  "prediction": "Real",
  "confidence": 0.97
}
```

## Training the Model

To train the model from scratch:

```bash
python main.py
```

> **Note:** GPU (CUDA) is strongly recommended for faster training. CPU training works but will be significantly slower.

## Use Cases

- Biometric authentication systems
- Passport and travel document verification
- Aadhaar and KYC validation pipelines
- Face recognition security layers
- Deepfake detection tools
- Digital identity fraud prevention

## Planned Enhancements

- React-based frontend dashboard for visual interaction
- Grad-CAM heatmap visualization to highlight manipulated regions
- Mobile application support
- Cloud deployment (AWS / GCP / Azure)
- Real-time video stream detection
- Multi-model ensemble for improved accuracy
- Explainable AI (XAI) reporting

## Results

The trained model reliably distinguishes between genuine and morphed facial images, achieving high confidence scores on both categories. It's well-suited for production use in identity verification workflows and security-focused applications.

## Author

**Satya Ganesh**
GitHub: [github.com/satyaganesh35](https://github.com/satyaganesh35)

## License

This project is intended for educational, research, and non-commercial use only.
