import cv2
import numpy as np
from typing import List, Tuple


def read_video_frames(path: str, max_frames: int | None = None, as_rgb: bool = True) -> Tuple[List[np.ndarray], float]:
	"""Read video into memory as a list of frames and return frames and fps.

	Args:
		path: Input video filepath.
		max_frames: Optional cap on number of frames to read.
		as_rgb: If True, convert BGR to RGB.

	Returns:
		(frames, fps)
	"""
	capture = cv2.VideoCapture(path)
	if not capture.isOpened():
		raise IOError(f"Failed to open video: {path}")
	fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
	frames: List[np.ndarray] = []
	count = 0
	while True:
		ret, frame = capture.read()
		if not ret:
			break
		if as_rgb:
			frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
		frames.append(frame)
		count += 1
		if max_frames is not None and count >= max_frames:
			break
	capture.release()
	return frames, float(fps)


def write_video_frames(path: str, frames: List[np.ndarray], fps: float, from_rgb: bool = True) -> None:
	"""Write frames to a video file using mp4v codec.

	Args:
		path: Output video path (e.g., .mp4).
		frames: List of HxWx3 uint8 frames.
		fps: Frames per second.
		from_rgb: If True, convert RGB to BGR before saving.
	"""
	if len(frames) == 0:
		raise ValueError("No frames to write")
	height, width = frames[0].shape[:2]
	fourcc = cv2.VideoWriter_fourcc(*"mp4v")
	writer = cv2.VideoWriter(path, fourcc, fps, (width, height))
	if not writer.isOpened():
		raise IOError(f"Failed to open writer for: {path}")
	for frame in frames:
		if frame.dtype != np.uint8:
			raise ValueError("Frames must be uint8")
		out = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if from_rgb else frame
		writer.write(out)
	writer.release()



