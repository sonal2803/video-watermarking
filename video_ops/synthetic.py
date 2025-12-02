import numpy as np
from typing import List, Tuple


def generate_synthetic_video(
	frames: int = 32,
	resolution: Tuple[int, int] = (224, 224),
	fps: float = 24.0,
	seed: int = 0,
) -> Tuple[List[np.ndarray], float]:
	"""Generate a simple synthetic RGB video: moving colored shapes.

	Returns list of uint8 frames and fps.
	"""
	rng = np.random.default_rng(seed)
	height, width = resolution
	video: List[np.ndarray] = []
	# Moving square parameters
	size = max(16, min(height, width) // 8)
	x, y = 0, 0
	dx, dy = 3, 2
	color = rng.integers(64, 255, size=3, dtype=np.uint8)
	for _ in range(frames):
		frame = np.zeros((height, width, 3), dtype=np.uint8)
		# Draw square
		x2, y2 = x + size, y + size
		frame[y:y2, x:x2] = color
		# Overlay gradient background for texture
		gradient = np.linspace(0, 255, width, dtype=np.uint8)
		frame = (0.6 * frame + 0.4 * gradient[None, :, None]).astype(np.uint8)
		video.append(frame)
		x += dx
		y += dy
		if x + size >= width or x <= 0:
			dx = -dx
			x = max(0, min(x, width - size))
		if y + size >= height or y <= 0:
			dy = -dy
			y = max(0, min(y, height - size))
	return video, float(fps)



