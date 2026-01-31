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
            
            logger.info(f"Downloading {self.model_name} to {self.models_dir}...")
            url = f"https://alphacephei.com/vosk/models/{self.model_name}.zip"
            response = requests.get(url, timeout=600, stream=True)
            response.raise_for_status()
            
            # Show download progress
            total_size = int(response.headers.get('content-length', 0))
            logger.info(f"Download size: {total_size / (1024*1024):.1f} MB")
            
            content = response.content
            
            logger.info(f"Extracting {self.model_name} to {self.models_dir}...")
            with zipfile.ZipFile(BytesIO(content)) as z:
                z.extractall(self.models_dir)
            
            logger.info(f"Model downloaded successfully: {self.model_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to download {self.model_name}: {e}")
            return False
    
    def initialize(self) -> bool:
        try:
            from vosk import Model, KaldiRecognizer
            
            if not self._download_model():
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
        self.last_text = ""
    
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
        
        # Only process every ~2 seconds to avoid overwhelming the API
        # Buffer size: SAMPLE_RATE * 2 bytes per sample * ~2 seconds
        if len(self.audio_buffer) >= SAMPLE_RATE * 2 * 2:  # ~2 seconds of audio
            try:
                # Convert raw PCM to AudioData (mono 16-bit)
                audio_data = sr.AudioData(self.audio_buffer, SAMPLE_RATE, 2)  # sample_width=2 (16-bit)
                text = self.recognizer.recognize_google(audio_data)
                self.last_text = text
                # We consume half the buffer to keep some context but allow new words
                self.audio_buffer = self.audio_buffer[len(self.audio_buffer)//2:]
                return text, "final"
            except sr.UnknownValueError:
                self.audio_buffer = self.audio_buffer[len(self.audio_buffer)//2:]
                return self.last_text, "partial"
            except sr.RequestError as e:
                logger.error(f"Google Speech Recognition error: {e}")
                return self.last_text, "partial"
            except Exception:
                return self.last_text, "partial"
        
        return self.last_text, "partial"
    
    def reset(self) -> None:
        self.audio_buffer = b""
        self.last_text = ""
        self.stats.latency_history = []
        self.stats.total_processed = 0


class MultiEngineManager:
    """Manages multiple STT engines for parallel comparison."""
    
    def __init__(self):
        self.engines: Dict[str, STTEngine] = {}
        self._loaded = False
    
    def load_engines(self) -> None:
        """Load all available engines."""
        if self._loaded:
            return
        
        # Define all engines to try
        engines_to_load = [
            VoskEngine("vosk-small", "Vosk Small", "#4CAF50", "vosk-model-small-en-us-0.15"),
            VoskEngine("vosk-lgraph", "Vosk LGraph", "#2196F3", "vosk-model-en-us-daanzu-20200905-lgraph"),
            VoskEngine("vosk-heavy", "Vosk Heavy", "#3F51B5", "vosk-model-en-us-0.22"),
            SphinxEngine(),
            SpeechRecognitionEngine(),
            DeepSpeechEngine(),
        ]
        
        for engine in engines_to_load:
            try:
                logger.info(f"Initializing engine: {engine.display_name}")
                if engine.initialize():
                    self.engines[engine.engine_id] = engine
                    logger.info(f"✓ Engine {engine.display_name} loaded")
                else:
                    logger.warning(f"✗ Engine {engine.display_name} failed to load")
            except Exception as e:
                logger.error(f"✗ Engine {engine.display_name} error: {e}")
        
        self._loaded = True
        logger.info(f"Loaded {len(self.engines)} engines")
    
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
        """Get information about loaded engines."""
        return [
            {
                "id": engine.engine_id,
                "display_name": engine.display_name,
                "color": engine.color
            }
            for engine in self.engines.values()
        ]


# Global instance
engine_manager = MultiEngineManager()
