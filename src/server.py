"""
FastAPI server for multi-engine real-time speech recognition comparison.
Features:
- Multiple STT engines running in parallel (Vosk, Sphinx, DeepSpeech)
- Noise cancellation with variable sensitivity
- Real-time statistics (latency, CPU usage)
"""

import os
import json
import logging
import psutil
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from src.models.model_manager import engine_manager
from src.audio.noise_filter import speech_enhancer, calculate_audio_level

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Multi-Engine STT Comparison")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="src/static"), name="static")

# Global state
process = psutil.Process(os.getpid())


@app.on_event("startup")
async def startup_event():
    """Register engines on startup (no loading)."""
    logger.info("Registering STT engines (lazy loading enabled)...")
    engine_manager.register_engines()
    logger.info("Engines registered. They will load when user starts a session.")


@app.get("/")
async def get():
    """Serve the main HTML page."""
    return FileResponse("src/static/index.html")


@app.get("/api/models")
async def get_models():
    """Get information about loaded engines only."""
    return {"models": engine_manager.get_engine_info()}


@app.get("/api/all-models")
async def get_all_models():
    """Get information about all engines (loaded + available for download)."""
    return {"models": engine_manager.get_all_engines_info()}


@app.post("/api/download-model/{model_id}")
async def download_model(model_id: str):
    """Download and load a specific model on-demand."""
    result = engine_manager.download_and_load_engine(model_id)
    return result


@app.post("/api/load-engines")
async def load_engines(data: dict):
    """Load selected engines for a session."""
    engine_ids = data.get("engines", [])
    if not engine_ids:
        return {"success": False, "message": "No engines specified"}
    
    result = engine_manager.load_selected_engines(engine_ids)
    return {"success": True, **result}


@app.post("/api/unload-engine")
async def unload_engine(data: dict):
    """Unload a specific engine to free memory."""
    engine_id = data.get("engine_id")
    if not engine_id:
        return {"success": False, "message": "No engine ID specified"}
    
    success = engine_manager.unload_engine(engine_id)
    if success:
        return {"success": True, "message": f"Engine {engine_id} unloaded"}
    return {"success": False, "message": "Engine not found or not loaded"}


@app.post("/api/unload-all")
async def unload_all_engines():
    """Unload all engines to free memory."""
    engine_manager.unload_all()
    return {"success": True, "message": "All engines unloaded"}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for real-time STT comparison.
    """
    await websocket.accept()
    logger.info("WebSocket connected")
    
    # Reset all engines for new session
    engine_manager.reset_all()
    
    # Session state
    sensitivity = 0.3
    improve_clarity = True  # Default to ON
    active_model = "all" # Default to all models
    
    # Calibration state
    is_calibrating = False
    calibration_chunks = []
    CALIBRATION_DURATION_CHUNKS = 50  # ~2-3 seconds depending on chunk size
    
    try:
        while True:
            message = await websocket.receive()
            
            # Handle text messages (config)
            if "text" in message:
                try:
                    data = json.loads(message["text"])
                    if data.get("type") == "config":
                        if "sensitivity" in data:
                            sensitivity = float(data.get("sensitivity"))
                        if "enhance" in data:
                            improve_clarity = bool(data.get("enhance"))
                        if "active_model" in data:
                            active_model = data.get("active_model")
                        
                        logger.info(f"Updated config: sens={sensitivity}, enhance={improve_clarity}, model={active_model}")
                        continue
                    
                    if data.get("type") == "start_calibration":
                        logger.info("Starting calibration...")
                        is_calibrating = True
                        calibration_chunks = []
                        await websocket.send_text(json.dumps({"type": "calibration_status", "status": "recording"}))
                        continue
                        
                except json.JSONDecodeError:
                    pass
            
            # Handle binary messages (audio)
            if "bytes" in message:
                audio_bytes = message["bytes"]
                
                # If calibrating, collect noise only
                if is_calibrating:
                    calibration_chunks.append(audio_bytes)
                    
                    if len(calibration_chunks) >= CALIBRATION_DURATION_CHUNKS:
                        # Finish calibration
                        is_calibrating = False
                        speech_enhancer.set_noise_profile(calibration_chunks)
                        calibration_chunks = []
                        logger.info("Calibration complete")
                        await websocket.send_text(json.dumps({"type": "calibration_status", "status": "complete"}))
                    continue # Skip normal processing while calibrating
                
                # Apply advanced audio processing (Noise Reduction + Bandpass + AGC)
                processed_bytes = speech_enhancer.process_audio(
                    audio_bytes, 
                    sensitivity=sensitivity,
                    improve_clarity=improve_clarity
                )
                
                # Get audio level (from processed audio to show effect of AGC)
                audio_level = calculate_audio_level(processed_bytes)
                
                # Process through active engine(s)
                if active_model == "all":
                    active_engines = None
                elif isinstance(active_model, list):
                    active_engines = active_model
                else:
                    active_engines = [active_model]
                
                results = engine_manager.process_audio(processed_bytes, active_engines=active_engines)
                
                # Get CPU usage
                cpu_percent = process.cpu_percent()
                
                # Build response
                response = {
                    "type": "results",
                    "audio_level": audio_level,
                    "cpu_percent": cpu_percent,
                    "models": []
                }
                
                for result in results:
                    response["models"].append({
                        "id": result.engine_id,
                        "result_type": result.result_type,
                        "text": result.text,
                        "stats": {
                            "display_name": result.stats.display_name,
                            "color": result.stats.color,
                            "latency_ms": round(result.stats.latency_ms, 2),
                            "avg_latency_ms": round(result.stats.avg_latency_ms, 2),
                            "latency_history": [round(l, 2) for l in result.stats.latency_history[-20:]]
                        }
                    })
                
                await websocket.send_text(json.dumps(response))
    
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
