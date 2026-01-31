"""
Advanced audio processing module for speech enhancement.
Includes:
- Noise reduction (spectral gating)
- Bandpass filtering (human vocal range 300-3400Hz)
- Automatic Gain Control (AGC) for distance normalization
- Pre-emphasis
"""

import numpy as np
from scipy import signal

class SpeechEnhancer:
    """Enhanced audio processing pipeline."""
    
    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate
        self.sos = self._design_bandpass_filter()
        self.nr_initialized = False
        self.target_level = 0.5  # Target RMS level for AGC
        self.noise_profile = None # Captured environmental noise

    def _design_bandpass_filter(self):
        """Design Butterworth bandpass filter for human speech (300-3400Hz)."""
        nyquist = self.sample_rate / 2
        low = 300 / nyquist
        high = 3400 / nyquist
        # 4th order filter (2nd order SOS section)
        sos = signal.butter(4, [low, high], btype='band', output='sos')
        return sos
    
    def apply_bandpass(self, audio_np: np.ndarray) -> np.ndarray:
        """Apply speech bandpass filter."""
        # Use sosfilt for stability
        filtered = signal.sosfilt(self.sos, audio_np)
        return filtered
    
    def apply_agc(self, audio_np: np.ndarray, max_gain_db: float = 30.0) -> np.ndarray:
        """Apply simple Automatic Gain Control."""
        rms = np.sqrt(np.mean(audio_np**2))
        
        if rms < 1e-6: # Silence
            return audio_np
            
        current_db = 20 * np.log10(rms)
        target_db = 20 * np.log10(self.target_level)
        gain_db = target_db - current_db
        
        # Limit max gain to avoid amplifying noise too much
        gain_db = min(gain_db, max_gain_db)
        gain_db = max(gain_db, 0) # Only boost, don't cut
        
        gain_factor = 10**(gain_db / 20)
        return audio_np * gain_factor
    
    def apply_preemphasis(self, audio_np: np.ndarray, coeff=0.97) -> np.ndarray:
        """Apply pre-emphasis filter to boost high freq."""
        return np.append(audio_np[0], audio_np[1:] - coeff * audio_np[:-1])

    def set_noise_profile(self, audio_bytes_list: list[bytes]):
        """Create a spectral profile from a list of audio chunks containing only noise."""
        try:
            full_noise = b"".join(audio_bytes_list)
            # Convert to float32
            self.noise_profile = np.frombuffer(full_noise, dtype=np.int16).astype(np.float32) / 32768.0
            print(f"Noise profile captured: {len(self.noise_profile)/self.sample_rate:.2f}s")
        except Exception as e:
            print(f"Error setting noise profile: {e}")
            self.noise_profile = None

    def process_audio(self, audio_bytes: bytes, sensitivity: float = 0.5, improve_clarity: bool = True) -> bytes:
        """
        Main processing pipeline.
        
        Args:
            audio_bytes: Raw PCM bytes
            sensitivity: Noise reduction amount (0.0 - 1.0)
            improve_clarity: Enable bandpass and AGC
        """
        try:
            # Convert to float32 normalized [-1, 1]
            audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            
            # 1. Noise Reduction (if enabled)
            if sensitivity > 0:
                import noisereduce as nr
                
                # If we have a calibrated profile, use it
                kwargs = {
                    'y': audio_np,
                    'sr': self.sample_rate,
                    'prop_decrease': sensitivity,
                    'stationary': True,
                    'n_fft': 512,
                    'hop_length': 128
                }
                
                if self.noise_profile is not None:
                    # Use the captured noise profile for precise subtraction
                    kwargs['y_noise'] = self.noise_profile
                
                audio_np = nr.reduce_noise(**kwargs)
            
            # 2. Clarity Enhancements (Bandpass + AGC)
            if improve_clarity:
                # Bandpass (focus on voice)
                audio_np = self.apply_bandpass(audio_np)
                
                # Pre-emphasis (sharpen consonants)
                audio_np = self.apply_preemphasis(audio_np)
                
                # AGC (boost quiet voices)
                audio_np = self.apply_agc(audio_np)
            
            # Clip and convert back to int16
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
