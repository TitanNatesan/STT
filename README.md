# STT - Real-Time Speech-to-Text Comparison System

Multi-engine real-time speech recognition with advanced audio processing.

## Features
- **Multi-Engine Comparison**: Vosk (3 models), Google Speech
- **Single Model Selection**: Focus on one engine to save resources
- **Noise Reduction**: Adjustable spectral gating
- **Voice Enhancement**: Bandpass filter, AGC, pre-emphasis
- **Environment Calibration**: Capture room noise for better cancellation

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run server
uvicorn src.server:app --reload
```

Open **http://localhost:8000**

## Project Structure
```
STT/
├── models/              # Vosk models (auto-downloaded)
├── src/
│   ├── audio/           # Audio processing (noise filter)
│   ├── models/          # STT engine manager
│   ├── static/          # Frontend (HTML, JS)
│   └── server.py        # FastAPI WebSocket server
├── requirements.txt
└── .gitignore
```

## Models (Auto-Downloaded)
| Model | Size | Use Case |
|-------|------|----------|
| vosk-model-small-en-us-0.15 | 40MB | Fast, low memory |
| vosk-model-en-us-daanzu-20200905-lgraph | 130MB | Balanced |
| vosk-model-en-us-0.22 | 1.8GB | Best accuracy |

## License
MIT
