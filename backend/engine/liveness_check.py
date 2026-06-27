import cv2
import numpy as np


def check_liveness(selfie_path: str) -> dict:
    """
    Basic passive anti-spoofing check using texture and frequency analysis.
    Flags likely 'photo of a photo' or screen-capture attacks.
    This is a heuristic check, not a deep-learning liveness model -
    intended as a first-layer filter, not a complete solution.
    """
    img = cv2.imread(selfie_path)
    if img is None:
        raise ValueError(f"Could not read selfie image: {selfie_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    f_transform = np.fft.fft2(gray)
    f_shift = np.fft.fftshift(f_transform)
    magnitude_spectrum = np.log(np.abs(f_shift) + 1)
    high_freq_energy = np.mean(magnitude_spectrum[magnitude_spectrum > np.percentile(magnitude_spectrum, 95)])

    color_std = np.std(img.reshape(-1, 3), axis=0).mean()

    spoof_flags = []
    spoof_score = 0

    if laplacian_var < 50:
        spoof_flags.append("Unusually low image sharpness/texture")
        spoof_score += 30

    if high_freq_energy > 8:
        spoof_flags.append("High-frequency pattern detected (possible screen/print artifact)")
        spoof_score += 30

    if color_std < 30:
        spoof_flags.append("Narrow color distribution (possible flat/printed image)")
        spoof_score += 20

    is_likely_spoof = spoof_score >= 50

    return {
        "is_likely_spoof": is_likely_spoof,
        "spoof_score": spoof_score,
        "spoof_flags": spoof_flags,
        "metrics": {
            "sharpness": round(laplacian_var, 2),
            "high_freq_energy": round(float(high_freq_energy), 2),
            "color_std": round(float(color_std), 2)
        }
    }