"""
Advanced audio processing module for speech enhancement.
Features:
- Adaptive noise estimation (continuous background analysis)
- Spectral noise reduction
- Bandpass filtering (speech range 300-3400Hz)
- Automatic Gain Control (AGC)
- Pre-emphasis for clarity
"""

import numpy as np
from scipy import signal
from collections import deque

class SpeechEnhancer:
    """Enhanced audio processing with adaptive noise reduction."""
    
    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate
        self.sos = self._design_bandpass_filter()
        self.target_level = 0.5
        
        # Adaptive noise estimation
        self.noise_profile = None
        self.noise_floor = 0.02  # Initial noise floor estimate
        self.noise_history = deque(maxlen=50)  # Rolling noise samples
        self.calibrated = False
        
        # Voice activity detection thresholds
        self.vad_threshold = 0.04
        self.speech_frames = 0
        self.silence_frames = 0

    def _design_bandpass_filter(self):
        """Design Butterworth bandpass filter for human speech."""
        nyquist = self.sample_rate / 2
        low = 300 / nyquist
        high = 3400 / nyquist
        sos = signal.butter(4, [low, high], btype='band', output='sos')
        return sos
    
    def apply_bandpass(self, audio_np: np.ndarray) -> np.ndarray:
        """Apply speech bandpass filter."""
        return signal.sosfilt(self.sos, audio_np)
    
    def apply_agc(self, audio_np: np.ndarray, max_gain_db: float = 20.0) -> np.ndarray:
        """Apply Automatic Gain Control."""
        rms = np.sqrt(np.mean(audio_np**2))
        
        if rms < 1e-6:
            return audio_np
            
        current_db = 20 * np.log10(rms + 1e-10)
        target_db = 20 * np.log10(self.target_level)
        gain_db = target_db - current_db
        
        gain_db = min(gain_db, max_gain_db)
        gain_db = max(gain_db, 0)
        
        gain_factor = 10**(gain_db / 20)
        return audio_np * gain_factor
    
    def apply_preemphasis(self, audio_np: np.ndarray, coeff=0.95) -> np.ndarray:
        """Apply pre-emphasis filter."""
        return np.append(audio_np[0], audio_np[1:] - coeff * audio_np[:-1])
    
    def is_speech(self, audio_np: np.ndarray) -> bool:
        """Simple Voice Activity Detection."""
        rms = np.sqrt(np.mean(audio_np**2))
        return rms > self.vad_threshold
    
    def update_noise_estimate(self, audio_np: np.ndarray):
        """Continuously update noise floor estimate during silence."""
        rms = np.sqrt(np.mean(audio_np**2))
        
        # Only update during apparent silence
        if rms < self.vad_threshold:
            self.silence_frames += 1
            self.speech_frames = 0
            
            # After sustained silence, update noise profile
            if self.silence_frames > 5:
                self.noise_history.append(audio_np.copy())
                
                # Update noise floor estimate
                self.noise_floor = 0.9 * self.noise_floor + 0.1 * rms
                
                # Build noise profile from recent silence
                if len(self.noise_history) >= 10:
                    self.noise_profile = np.mean([np.abs(n).mean() for n in self.noise_history])
        else:
            self.speech_frames += 1
            self.silence_frames = 0

    def set_noise_profile(self, audio_bytes_list: list):
        """Calibrate from explicit noise capture."""
        try:
            full_noise = b"".join(audio_bytes_list)
            noise_np = np.frombuffer(full_noise, dtype=np.int16).astype(np.float32) / 32768.0
            self.noise_profile = noise_np
            self.noise_floor = np.sqrt(np.mean(noise_np**2))
            self.vad_threshold = self.noise_floor * 2.5  # Set VAD above noise
            self.calibrated = True
            print(f"✓ Calibrated: noise_floor={self.noise_floor:.4f}, vad_threshold={self.vad_threshold:.4f}")
            return True
        except Exception as e:
            print(f"Calibration error: {e}")
            return False

    def process_audio(self, audio_bytes: bytes, sensitivity: float = 0.5, improve_clarity: bool = True) -> bytes:
        """
        Main processing pipeline with adaptive noise reduction.
        """
        try:
            audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            
            # Update noise estimate continuously
            self.update_noise_estimate(audio_np)
            
            # 1. Noise Reduction
            if sensitivity > 0:
                import noisereduce as nr
                
                # Use calibrated profile or adaptive estimation
                if self.calibrated and self.noise_profile is not None:
                    audio_np = nr.reduce_noise(
                        y=audio_np,
                        y_noise=self.noise_profile if isinstance(self.noise_profile, np.ndarray) else None,
                        sr=self.sample_rate,
                        prop_decrease=sensitivity,
                        stationary=True,
                        n_fft=512,
                        hop_length=128
                    )
                else:
                    # Adaptive mode - adjust based on noise floor
                    adjusted_sensitivity = sensitivity * (1 + self.noise_floor * 5)
                    adjusted_sensitivity = min(adjusted_sensitivity, 1.0)
                    
                    audio_np = nr.reduce_noise(
                        y=audio_np,
                        sr=self.sample_rate,
                        prop_decrease=adjusted_sensitivity,
                        stationary=False,  # Non-stationary for adaptive
                        n_fft=512,
                        hop_length=128
                    )
            
            # 2. Voice Enhancement
            if improve_clarity:
                audio_np = self.apply_bandpass(audio_np)
                audio_np = self.apply_preemphasis(audio_np)
                audio_np = self.apply_agc(audio_np)
            
            # Clip and convert back
            audio_np = np.clip(audio_np, -1.0, 1.0)
            return (audio_np * 32767).astype(np.int16).tobytes()
            
        except Exception as e:
            print(f"Audio processing error: {e}")
            return audio_bytes


# Global instance
speech_enhancer = SpeechEnhancer()

def calculate_audio_level(audio_bytes: bytes) -> float:
    """Calculate RMS level for visualization."""
    audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
    if len(audio_np) == 0:
        return 0.0
    rms = np.sqrt(np.mean(audio_np ** 2)) / 32768.0
    return float(min(1.0, rms * 5))
