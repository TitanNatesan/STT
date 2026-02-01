"""
Multi-engine model manager for parallel speech recognition comparison.
Supports: Vosk (multiple models), CMU Sphinx, DeepSpeech
"""

import os
import sys
import json
import time
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000


@dataclass
class EngineStats:
    """Statistics for a single engine."""
    engine_id: str
    display_name: str
    color: str
    latency_ms: float = 0.0
    avg_latency_ms: float = 0.0
    total_processed: int = 0
    latency_history: List[float] = field(default_factory=list)


@dataclass
class RecognitionResult:
    """Result from a single engine."""
    engine_id: str
    result_type: str  # "partial" or "final"
    text: str
    stats: EngineStats


class STTEngine(ABC):
    """Abstract base class for STT engines."""
    
    def __init__(self, engine_id: str, display_name: str, color: str):
        self.engine_id = engine_id
        self.display_name = display_name
        self.color = color
        self.stats = EngineStats(engine_id, display_name, color)
        self._initialized = False
    
    @abstractmethod
    def initialize(self) -> bool:
        """Initialize the engine. Returns True if successful."""
        pass
    
    @abstractmethod
    def process_audio(self, audio_bytes: bytes) -> Tuple[str, str]:
        """Process audio and return (text, result_type)."""
        pass
    
    @abstractmethod
    def reset(self) -> None:
        """Reset the engine for a new session."""
        pass
    
    def update_stats(self, processing_time_ms: float) -> None:
        """Update statistics after processing."""
        self.stats.latency_ms = processing_time_ms
        self.stats.total_processed += 1
        self.stats.latency_history.append(processing_time_ms)
        if len(self.stats.latency_history) > 50:
            self.stats.latency_history.pop(0)
        self.stats.avg_latency_ms = sum(self.stats.latency_history) / len(self.stats.latency_history)


class VoskEngine(STTEngine):
    """Vosk-based STT engine."""
    
    def __init__(self, engine_id: str, display_name: str, color: str, model_name: str):
        super().__init__(engine_id, display_name, color)
        self.model_name = model_name
        self.model = None
        self.recognizer = None
        # Use project-level models directory
        self.models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "models")
        self.model_path = os.path.join(self.models_dir, model_name)
    
    def _download_model(self) -> bool:
        """Download model if not present in models directory."""
        # Create models directory if it doesn't exist
        os.makedirs(self.models_dir, exist_ok=True)
        
        if os.path.exists(self.model_path):
            logger.info(f"Model found: {self.model_path}")
            return True
        
        try:
            import requests
            import zipfile
            from io import BytesIO
            from tqdm import tqdm
            
            logger.info(f"Downloading {self.model_name} to {self.models_dir}...")
            url = f"https://alphacephei.com/vosk/models/{self.model_name}.zip"
            response = requests.get(url, timeout=600, stream=True)
            response.raise_for_status()
            
            # Get total file size
            total_size = int(response.headers.get('content-length', 0))
            block_size = 8192  # 8KB chunks
            
            # Download with progress bar
            chunks = []
            with tqdm(
                total=total_size,
                unit='B',
                unit_scale=True,
                unit_divisor=1024,
                desc=f"Downloading {self.model_name}",
                ncols=80
            ) as pbar:
                for chunk in response.iter_content(chunk_size=block_size):
                    if chunk:
                        chunks.append(chunk)
                        pbar.update(len(chunk))
            
            content = b''.join(chunks)
            
            logger.info(f"Extracting {self.model_name} to {self.models_dir}...")
            with zipfile.ZipFile(BytesIO(content)) as z:
                z.extractall(self.models_dir)
            
            logger.info(f"Model downloaded successfully: {self.model_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to download {self.model_name}: {e}")
            return False
    
    def model_exists(self) -> bool:
        """Check if model is already downloaded."""
        return os.path.exists(self.model_path)
    
    def initialize(self, download_if_missing: bool = False) -> bool:
        """Initialize engine. Only downloads if download_if_missing=True."""
        try:
            from vosk import Model, KaldiRecognizer
            
            # Check if model exists
            if not self.model_exists():
                if download_if_missing:
                    if not self._download_model():
                        return False
                else:
                    logger.info(f"Model not found (skipping): {self.model_name}")
                    return False
            
            logger.info(f"Loading Vosk model: {self.model_path}")
            self.model = Model(self.model_path)
            self.recognizer = KaldiRecognizer(self.model, SAMPLE_RATE)
            self._initialized = True
            logger.info(f"Vosk engine {self.engine_id} initialized")
            return True
        except Exception as e:
            logger.error(f"Vosk engine {self.engine_id} failed to initialize: {e}")
            return False
    
    def process_audio(self, audio_bytes: bytes) -> Tuple[str, str]:
        if not self._initialized:
            return "", "partial"
        
        if self.recognizer.AcceptWaveform(audio_bytes):
            result = json.loads(self.recognizer.Result())
            return result.get("text", ""), "final"
        else:
            result = json.loads(self.recognizer.PartialResult())
            return result.get("partial", ""), "partial"
    
    def reset(self) -> None:
        if self.model:
            from vosk import KaldiRecognizer
            self.recognizer = KaldiRecognizer(self.model, SAMPLE_RATE)
        self.stats.latency_history = []
        self.stats.total_processed = 0


class SphinxEngine(STTEngine):
    """CMU Sphinx-based STT engine using pocketsphinx."""
    
    def __init__(self):
        super().__init__("sphinx", "CMU Sphinx", "#FF9800")
        self.decoder = None
        self.in_speech = False
        self.audio_buffer = b""
    
    def initialize(self) -> bool:
        try:
            from pocketsphinx import Pocketsphinx, get_model_path
            
            model_path = get_model_path()
            logger.info(f"Initializing Sphinx with model: {model_path}")
            
            self.decoder = Pocketsphinx(
                hmm=os.path.join(model_path, 'en-us'),
                lm=os.path.join(model_path, 'en-us.lm.bin'),
                dict=os.path.join(model_path, 'cmudict-en-us.dict')
            )
            self._initialized = True
            logger.info("Sphinx engine initialized")
            return True
        except Exception as e:
            logger.error(f"Sphinx engine failed to initialize: {e}")
            return False
    
    def process_audio(self, audio_bytes: bytes) -> Tuple[str, str]:
        if not self._initialized:
            return "", "partial"
        
        try:
            # Accumulate audio for batch processing (Sphinx works better with chunks)
            self.audio_buffer += audio_bytes
            
            # Process when we have enough audio (~0.5 seconds)
            if len(self.audio_buffer) >= SAMPLE_RATE:
                audio_np = np.frombuffer(self.audio_buffer, dtype=np.int16)
                self.decoder.decode(audio_np, SAMPLE_RATE)
                text = self.decoder.hypothesis() or ""
                self.audio_buffer = b""
                return text, "final" if text else "partial"
            
            return "", "partial"
        except Exception as e:
            logger.error(f"Sphinx processing error: {e}")
            return "", "partial"
    
    def reset(self) -> None:
        self.audio_buffer = b""
        self.stats.latency_history = []
        self.stats.total_processed = 0


class DeepSpeechEngine(STTEngine):
    """Mozilla DeepSpeech engine (deprecated but included for comparison)."""
    
    def __init__(self):
        super().__init__("deepspeech", "DeepSpeech", "#9C27B0")
        self.model = None
        self.stream = None
    
    def initialize(self) -> bool:
        try:
            import deepspeech
            
            model_path = "deepspeech-0.9.3-models.pbmm"
            scorer_path = "deepspeech-0.9.3-models.scorer"
            
            # Check if model exists
            if not os.path.exists(model_path):
                logger.warning("DeepSpeech model not found. Please download from https://github.com/mozilla/DeepSpeech/releases")
                return False
            
            logger.info("Loading DeepSpeech model...")
            self.model = deepspeech.Model(model_path)
            
            if os.path.exists(scorer_path):
                self.model.enableExternalScorer(scorer_path)
            
            self.stream = self.model.createStream()
            self._initialized = True
            logger.info("DeepSpeech engine initialized")
            return True
        except ImportError:
            logger.warning("DeepSpeech not installed (requires Python < 3.10)")
            return False
        except Exception as e:
            logger.error(f"DeepSpeech engine failed to initialize: {e}")
            return False
    
    def process_audio(self, audio_bytes: bytes) -> Tuple[str, str]:
        if not self._initialized or not self.stream:
            return "", "partial"
        
        try:
            audio_np = np.frombuffer(audio_bytes, dtype=np.int16)
            self.stream.feedAudioContent(audio_np)
            text = self.stream.intermediateDecode()
            return text, "partial"
        except Exception as e:
            logger.error(f"DeepSpeech processing error: {e}")
            return "", "partial"
    
    def reset(self) -> None:
        if self.model:
            self.stream = self.model.createStream()
        self.stats.latency_history = []
        self.stats.total_processed = 0


class SpeechRecognitionEngine(STTEngine):
    """Engine using the 'SpeechRecognition' package with Google backend."""
    
    def __init__(self):
        super().__init__("google", "Google (SpeechRec)", "#EA4335")
        self.recognizer = None
        self.audio_buffer = b""
        self.processed_text = ""  # Accumulated final text
    
    def initialize(self) -> bool:
        try:
            import speech_recognition as sr
            self.recognizer = sr.Recognizer()
            self._initialized = True
            logger.info("SpeechRecognition engine initialized")
            return True
        except Exception as e:
            logger.error(f"SpeechRecognition engine failed to initialize: {e}")
            return False
    
    def process_audio(self, audio_bytes: bytes) -> Tuple[str, str]:
        if not self._initialized:
            return "", "partial"
        
        import speech_recognition as sr
        
        # Accumulate audio
        self.audio_buffer += audio_bytes
        
        # Process every ~3 seconds for better accuracy
        buffer_duration = len(self.audio_buffer) / (SAMPLE_RATE * 2)  # seconds
        
        if buffer_duration >= 3.0:
            try:
                # Convert raw PCM to AudioData (mono 16-bit)
                audio_data = sr.AudioData(self.audio_buffer, SAMPLE_RATE, 2)
                text = self.recognizer.recognize_google(audio_data)
                
                if text and text.strip():
                    # Append new text, clear buffer completely
                    self.processed_text = text
                    self.audio_buffer = b""  # Clear fully to avoid duplication
                    return text, "final"
                else:
                    self.audio_buffer = b""
                    return "", "partial"
                    
            except sr.UnknownValueError:
                # No speech detected - clear buffer
                self.audio_buffer = b""
                return "", "partial"
            except sr.RequestError as e:
                logger.error(f"Google Speech Recognition error: {e}")
                self.audio_buffer = b""
                return "", "partial"
            except Exception:
                self.audio_buffer = b""
                return "", "partial"
        
        # Still accumulating - return empty (no duplication)
        return "", "partial"
    
    def reset(self) -> None:
        self.audio_buffer = b""
        self.processed_text = ""
        self.stats.latency_history = []
        self.stats.total_processed = 0


class WhisperEngine(STTEngine):
    """OpenAI Whisper-based STT engine."""
    
    MODELS = {
        "tiny": "tiny",
        "base": "base", 
        "small": "small",
        "tiny.en": "tiny.en",
        "base.en": "base.en",
    }
    
    def __init__(self, model_size: str = "tiny"):
        # Create display name
        display_name = f"Whisper {model_size.replace('.en', ' (EN)').title()}"
        color = "#F59E0B" if ".en" in model_size else "#10B981"
        super().__init__(f"whisper-{model_size}", display_name, color)
        self.model_size = model_size
        self.model = None
        self.audio_buffer = b""
    
    def model_exists(self) -> bool:
        """Check if model exists in cache."""
        import os
        try:
            # Check default Whisper cache location
            cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "whisper")
            if not os.path.exists(cache_dir):
                return False
            
            # Look for model file (e.g., tiny.pt, base.pt)
            for f in os.listdir(cache_dir):
                if f.endswith(".pt") and os.path.getsize(os.path.join(cache_dir, f)) > 10_000_000:
                    return True
            return False
        except Exception:
            return False

    def initialize(self, download_if_missing: bool = False) -> bool:
        try:
            if not download_if_missing and not self.model_exists():
                return False

            import whisper
            logger.info(f"Loading Whisper {self.model_size} model...")
            # in_memory=True prevents some re-download issues
            self.model = whisper.load_model(self.model_size, in_memory=True) 
            self._initialized = True
            logger.info(f"Whisper {self.model_size} engine initialized")
            return True
        except ImportError:
            logger.warning("Whisper not installed. Run: pip install openai-whisper")
            return False
        except Exception as e:
            logger.error(f"Whisper engine failed to initialize: {e}")
            return False
    
    def process_audio(self, audio_bytes: bytes) -> Tuple[str, str]:
        if not self._initialized or self.model is None:
            return "", "partial"
        
        import numpy as np
        
        # Accumulate audio (~2.5 seconds for near-real-time)
        self.audio_buffer += audio_bytes
        buffer_duration = len(self.audio_buffer) / (SAMPLE_RATE * 2)
        
        if buffer_duration >= 2.5:
            try:
                # Convert to float32
                audio_np = np.frombuffer(self.audio_buffer, dtype=np.int16).astype(np.float32) / 32768.0
                
                # Whisper expects float32 audio at 16kHz
                # Constrained to English (US/Indian) for better accuracy
                result = self.model.transcribe(
                    audio_np,
                    language="en",  # Force English detection
                    task="transcribe",  # Not translate
                    fp16=False,
                    no_speech_threshold=0.5,
                    condition_on_previous_text=False  # Better for real-time
                )
                
                text = result.get("text", "").strip()
                self.audio_buffer = b""  # Clear buffer
                
                if text:
                    return text, "final"
                return "", "partial"
                
            except Exception as e:
                logger.error(f"Whisper processing error: {e}")
                self.audio_buffer = b""
                return "", "partial"
        
        return "", "partial"
    
    def reset(self) -> None:
        self.audio_buffer = b""
        self.stats.latency_history = []
        self.stats.total_processed = 0


class FasterWhisperEngine(STTEngine):
    """Faster-Whisper based STT engine using CTranslate2."""
    
    def __init__(self, model_size: str = "tiny"):
        super().__init__(f"faster-{model_size}", f"Faster-Whisper {model_size.title()}", "#06B6D4")
        self.model_size = model_size
        self.model = None
        self.audio_buffer = b""

    def model_exists(self) -> bool:
        """Check if faster-whisper model is cached."""
        import os
        try:
            # Faster-whisper downloads models to HF cache by default
            cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
            # Usually models like Systran/faster-whisper-tiny
            model_slug = f"models--Systran--faster-whisper-{self.model_size}"
            if os.path.exists(os.path.join(cache_dir, model_slug)):
                return True
            return False
        except Exception:
            return False

    def initialize(self, download_if_missing: bool = False) -> bool:
        try:
            if not download_if_missing and not self.model_exists():
                return False

            from faster_whisper import WhisperModel
            import torch
            
            device = "cuda" if torch.cuda.is_available() else "cpu"
            compute_type = "float16" if device == "cuda" else "int8"
            
            logger.info(f"Loading Faster-Whisper {self.model_size} on {device} ({compute_type})...")
            self.model = WhisperModel(self.model_size, device=device, compute_type=compute_type)
            self._initialized = True
            logger.info(f"Faster-Whisper {self.model_size} engine initialized")
            return True
        except ImportError:
            logger.warning("faster-whisper not installed")
            return False
        except Exception as e:
            logger.error(f"Faster-Whisper engine failed to initialize: {e}")
            return False

    def process_audio(self, audio_bytes: bytes) -> Tuple[str, str]:
        if not self._initialized or self.model is None:
            return "", "partial"
        
        import numpy as np
        
        # Accumulate audio (~2 seconds for near-real-time)
        self.audio_buffer += audio_bytes
        buffer_duration = len(self.audio_buffer) / (SAMPLE_RATE * 2)
        
        if buffer_duration >= 2.0:
            try:
                audio_np = np.frombuffer(self.audio_buffer, dtype=np.int16).astype(np.float32) / 32768.0
                
                # Faster-whisper with language constraint and VAD
                segments, info = self.model.transcribe(
                    audio_np, 
                    beam_size=5,
                    language="en",  # Force English detection
                    task="transcribe",  # Not translate
                    condition_on_previous_text=False,  # Better for real-time
                    vad_filter=True  # Voice activity detection
                )
                
                text = ""
                for segment in segments:
                    text += segment.text + " "
                
                text = text.strip()
                self.audio_buffer = b""
                
                if text:
                    return text, "final"
                return "", "partial"
                
            except Exception as e:
                logger.error(f"Faster-Whisper processing error: {e}")
                self.audio_buffer = b""
                return "", "partial"
        
        return "", "partial"

    def reset(self) -> None:
        self.audio_buffer = b""
        self.stats.latency_history = []
        self.stats.total_processed = 0


class Wav2Vec2Engine(STTEngine):
    """HuggingFace Wav2Vec2-based STT engine."""
    
    def __init__(self, engine_id: str = "wav2vec2", display_name: str = "Wav2Vec2", 
                 color: str = "#8B5CF6", model_name: str = "facebook/wav2vec2-base-960h"):
        super().__init__(engine_id, display_name, color)
        self.model_name = model_name
        self.processor = None
        self.model = None
        self.audio_buffer = b""

    def model_exists(self) -> bool:
        """Check if HuggingFace model is cached."""
        import os
        try:
            # Check standard HF cache
            cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
            model_dir_name = "models--" + self.model_name.replace("/", "--")
            full_path = os.path.join(cache_dir, model_dir_name)
            
            if os.name == 'nt':
                 # Windows usually uses %USERPROFILE%/.cache
                 cache_dir = os.path.join(os.environ.get("USERPROFILE"), ".cache", "huggingface", "hub")
                 full_path = os.path.join(cache_dir, model_dir_name)

            if os.path.exists(full_path) and os.path.isdir(full_path):
                # Check snapshots
                snapshots = os.path.join(full_path, "snapshots")
                if os.path.exists(snapshots) and os.listdir(snapshots):
                    return True
            return False
        except Exception:
            return False
    
    def initialize(self, download_if_missing: bool = False) -> bool:
        try:
            if not download_if_missing and not self.model_exists():
                return False

            from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
            import torch
            
            logger.info(f"Loading Wav2Vec2 model: {self.model_name}")
            self.processor = Wav2Vec2Processor.from_pretrained(self.model_name)
            self.model = Wav2Vec2ForCTC.from_pretrained(self.model_name)
            self.model.eval()
            
            if torch.cuda.is_available():
                self.model = self.model.cuda()
                logger.info("Wav2Vec2 using CUDA GPU")
            
            self._initialized = True
            logger.info("Wav2Vec2 engine initialized")
            return True
        except ImportError:
            logger.warning("Transformers/torch not installed")
            return False
        except Exception as e:
            logger.error(f"Wav2Vec2 engine failed to initialize: {e}")
            return False

    
    def process_audio(self, audio_bytes: bytes) -> Tuple[str, str]:
        if not self._initialized:
            return "", "partial"
        
        import numpy as np
        import torch
        
        # Accumulate audio (~3 seconds)
        self.audio_buffer += audio_bytes
        buffer_duration = len(self.audio_buffer) / (SAMPLE_RATE * 2)
        
        if buffer_duration >= 3.0:
            try:
                # Convert to float32
                audio_np = np.frombuffer(self.audio_buffer, dtype=np.int16).astype(np.float32) / 32768.0
                
                # Process through Wav2Vec2
                inputs = self.processor(
                    audio_np, 
                    sampling_rate=SAMPLE_RATE, 
                    return_tensors="pt",
                    padding=True
                )
                
                if torch.cuda.is_available():
                    inputs = {k: v.cuda() for k, v in inputs.items()}
                
                with torch.no_grad():
                    logits = self.model(**inputs).logits
                
                predicted_ids = torch.argmax(logits, dim=-1)
                text = self.processor.batch_decode(predicted_ids)[0].strip()
                
                self.audio_buffer = b""
                
                if text:
                    return text.lower(), "final"
                return "", "partial"
                
            except Exception as e:
                logger.error(f"Wav2Vec2 processing error: {e}")
                self.audio_buffer = b""
                return "", "partial"
        
        return "", "partial"
    
    def reset(self) -> None:
        self.audio_buffer = b""
        self.stats.latency_history = []
        self.stats.total_processed = 0


class MultiEngineManager:
    """Manages multiple STT engines for parallel comparison with lazy loading."""
    
    def __init__(self):
        self.engines: Dict[str, STTEngine] = {}  # Currently loaded engines
        self.available_engines: Dict[str, STTEngine] = {}  # Registered but not loaded
        self._registered = False
    
    def register_engines(self) -> None:
        """Register all available engines without loading them."""
        if self._registered:
            return
        
        # Define all engines
        all_engines = [
            # Vosk engines (offline, lightweight)
            VoskEngine("vosk-small", "Vosk Small (US)", "#4CAF50", "vosk-model-small-en-us-0.15"),
            VoskEngine("vosk-lgraph", "Vosk LGraph", "#2196F3", "vosk-model-en-us-daanzu-20200905-lgraph"),
            VoskEngine("vosk-heavy", "Vosk Heavy (US)", "#3F51B5", "vosk-model-en-us-0.22"),
            # Whisper engines (OpenAI, offline)
            WhisperEngine("tiny"),
            WhisperEngine("base"),
            # Edge-optimized Whisper (English-only, faster)
            WhisperEngine("tiny.en"),
            WhisperEngine("base.en"),
            # Faster-Whisper engines
            FasterWhisperEngine("tiny"),
            FasterWhisperEngine("base"),
            # Google Speech Recognition (online)
            SpeechRecognitionEngine(),
        ]
        
        for engine in all_engines:
            self.available_engines[engine.engine_id] = engine
            logger.info(f"📋 Registered engine: {engine.display_name}")
        
        self._registered = True
        logger.info(f"Registered {len(self.available_engines)} engines (none loaded yet)")
    
    def load_engines(self) -> None:
        """Legacy method - just registers engines, doesn't load."""
        self.register_engines()
    
    def load_selected_engines(self, engine_ids: List[str]) -> Dict:
        """Load specific engines on-demand. Called when user starts a session."""
        self.register_engines()  # Ensure engines are registered
        
        loaded = []
        failed = []
        already_loaded = []
        
        for engine_id in engine_ids:
            # Skip if already loaded
            if engine_id in self.engines:
                already_loaded.append(engine_id)
                continue
            
            # Check if engine exists
            if engine_id not in self.available_engines:
                failed.append({"id": engine_id, "reason": "Engine not found"})
                continue
            
            engine = self.available_engines[engine_id]
            
            try:
                logger.info(f"🔄 Loading engine: {engine.display_name}")
                
                # Check if model exists for download-based engines
                download_needed = False
                if hasattr(engine, "model_exists") and not engine.model_exists():
                    download_needed = True
                    logger.info(f"📥 Model not found, will download: {engine.display_name}")
                
                # Initialize (with download if needed)
                init_kwargs = {"download_if_missing": download_needed} if hasattr(engine.initialize, '__code__') and 'download_if_missing' in engine.initialize.__code__.co_varnames else {}
                
                if engine.initialize(**init_kwargs) if init_kwargs else engine.initialize():
                    self.engines[engine_id] = engine
                    loaded.append(engine_id)
                    logger.info(f"✓ Engine {engine.display_name} loaded")
                else:
                    failed.append({"id": engine_id, "reason": "Initialization failed"})
                    logger.warning(f"✗ Engine {engine.display_name} failed to load")
            except Exception as e:
                failed.append({"id": engine_id, "reason": str(e)})
                logger.error(f"✗ Engine {engine.display_name} error: {e}")
        
        return {
            "loaded": loaded,
            "already_loaded": already_loaded,
            "failed": failed,
            "total_active": len(self.engines)
        }
    
    def unload_engine(self, engine_id: str) -> bool:
        """Unload an engine to free memory."""
        if engine_id in self.engines:
            engine = self.engines[engine_id]
            engine.reset()
            del self.engines[engine_id]
            logger.info(f"🗑️ Unloaded engine: {engine.display_name}")
            return True
        return False
    
    def unload_all(self) -> None:
        """Unload all engines."""
        for engine_id in list(self.engines.keys()):
            self.unload_engine(engine_id)
    
    def reset_all(self) -> None:
        """Reset all engines for a new session."""
        for engine in self.engines.values():
            engine.reset()
    
    def process_audio(self, audio_bytes: bytes, active_engines: List[str] = None) -> List[RecognitionResult]:
        """Process audio through all engines and return results."""
        results = []
        
        for engine_id, engine in self.engines.items():
            # Filter if active_engines is provided
            if active_engines and "all" not in active_engines and engine_id not in active_engines:
                continue
                
            start_time = time.perf_counter()
            
            try:
                text, result_type = engine.process_audio(audio_bytes)
            except Exception as e:
                logger.error(f"Engine {engine_id} error: {e}")
                text, result_type = "", "partial"
            
            processing_time_ms = (time.perf_counter() - start_time) * 1000
            engine.update_stats(processing_time_ms)
            
            results.append(RecognitionResult(
                engine_id=engine_id,
                result_type=result_type,
                text=text,
                stats=engine.stats
            ))
        
        return results
    
    def get_engine_info(self) -> List[Dict]:
        """Get information about loaded engines only."""
        return [
            {
                "id": engine.engine_id,
                "display_name": engine.display_name,
                "color": engine.color,
                "status": "ready"
            }
            for engine in self.engines.values()
        ]
    
    def get_all_engines_info(self) -> List[Dict]:
        """Get information about all engines (registered + loaded status)."""
        self.register_engines()  # Ensure engines are registered
        
        all_info = []
        
        for engine_id, engine in self.available_engines.items():
            # Check if loaded
            is_loaded = engine_id in self.engines
            
            # Check if model exists (for download-based engines)
            model_available = True
            if hasattr(engine, "model_exists"):
                model_available = engine.model_exists()
            
            if is_loaded:
                status = "ready"
            elif model_available:
                status = "available"  # Model exists but not loaded
            else:
                status = "not_downloaded"  # Model needs to be downloaded
            
            all_info.append({
                "id": engine.engine_id,
                "display_name": engine.display_name,
                "color": engine.color,
                "status": status
            })
        
        return all_info
    
    def download_and_load_engine(self, engine_id: str) -> Dict:
        """Download and load a specific engine on-demand."""
        return self.load_selected_engines([engine_id])


# Global instance
engine_manager = MultiEngineManager()

