import os
import json
from typing import List, Tuple
try:
	from torch.utils.data import Dataset  # type: ignore[import]
except Exception:  # type: ignore
	Dataset = object  # fallback for static checkers
try:
	import cv2  # type: ignore[import]
except Exception:  # type: ignore
	cv2 = None


class KineticsSubset(Dataset):
	"""Loads a curated Kinetics subset from a manifest JSON.

	Manifest format:
	{
	  "videos": [
	    {"path": "data/kinetics_subset/jumping_jacks/xxx.mp4"},
	    ...
	  ]
	}
	"""

	def __init__(self, manifest_path: str):
		with open(manifest_path, 'r', encoding='utf-8') as f:
			data = json.load(f)
		self.videos: List[str] = [v["path"] for v in data.get("videos", [])]
		if len(self.videos) == 0:
			raise FileNotFoundError("Manifest has no videos")

	def __len__(self) -> int:
		return len(self.videos)

	def __getitem__(self, idx: int):
		path = self.videos[idx]
		if not os.path.exists(path):
			raise FileNotFoundError(path)
		if cv2 is None:
			raise ImportError("OpenCV (cv2) is required to read videos")
		cap = cv2.VideoCapture(path)
		if not cap.isOpened():
			raise IOError(f"Failed to open {path}")
		fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
		frames: List = []
		while True:
			ret, frame = cap.read()
			if not ret:
				break
			frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
			frames.append(frame)
		cap.release()
		return frames, float(fps), path


