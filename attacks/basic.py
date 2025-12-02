import cv2
import numpy as np
from typing import List


def crop_frames(frames: List[np.ndarray], top: int, left: int, height: int, width: int) -> List[np.ndarray]:
	"""Center-safe crop with bounds checks; if crop exceeds, it pads with black.
	"""
	output: List[np.ndarray] = []
	for frame in frames:
		h, w = frame.shape[:2]
		t0, l0 = max(0, top), max(0, left)
		b0, r0 = min(h, top + height), min(w, left + width)
		cropped = frame[t0:b0, l0:r0]
		if cropped.shape[0] != height or cropped.shape[1] != width:
			canvas = np.zeros((height, width, 3), dtype=frame.dtype)
			canvas[:cropped.shape[0], :cropped.shape[1]] = cropped
			cropped = canvas
		output.append(cropped)
	return output


def compress_frames(frames: List[np.ndarray], quality: int = 23) -> List[np.ndarray]:
	"""Approximate H.264-like compression using JPEG per frame.
	quality in [0..51] typical for CRF; we map to JPEG 0..100.
	"""
	jpeg_q = int(np.clip(100 - (quality * 2), 5, 95))
	output: List[np.ndarray] = []
	for frame in frames:
		encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q]
		ok, enc = cv2.imencode('.jpg', cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), encode_param)
		if not ok:
			raise IOError("JPEG encode failed")
		dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
		output.append(cv2.cvtColor(dec, cv2.COLOR_BGR2RGB))
	return output


def change_fps_frames(frames: List[np.ndarray], input_fps: float, target_fps: float) -> List[np.ndarray]:
	"""Change frame rate by uniform sampling or duplication.
	"""
	if target_fps <= 0 or input_fps <= 0:
		raise ValueError("fps must be > 0")
	ratio = target_fps / input_fps
	if ratio == 1.0:
		return frames
	new_len = max(1, int(round(len(frames) * ratio)))
	indices = np.linspace(0, max(0, len(frames) - 1), new_len)
	indices = np.clip(np.round(indices).astype(int), 0, len(frames) - 1)
	return [frames[i] for i in indices]


