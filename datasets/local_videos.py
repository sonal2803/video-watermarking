import os
try:
	import cv2
except Exception:  # type: ignore
	cv2 = None
from typing import List, Tuple
from torch.utils.data import Dataset  # type: ignore[import]


class LocalVideoFolder(Dataset):
	"""Iterates over all video files in a folder (non-recursive by default)."""

	def __init__(self, root: str, extensions: Tuple[str, ...] = (".mp4", ".mov", ".avi"), recursive: bool = False):
		self.files: List[str] = []
		if recursive:
			for dirpath, _, filenames in os.walk(root):
				for f in filenames:
					if f.lower().endswith(extensions):
						self.files.append(os.path.join(dirpath, f))
		else:
			for f in os.listdir(root):
				if f.lower().endswith(extensions):
					self.files.append(os.path.join(root, f))
		self.files.sort()
		if len(self.files) == 0:
			raise FileNotFoundError(f"No videos found in {root}")

	def __len__(self) -> int:
		return len(self.files)

	def __getitem__(self, idx: int):
		path = self.files[idx]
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


