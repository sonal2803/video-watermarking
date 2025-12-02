import numpy as np
from dataclasses import replace
from typing import List, Tuple

from .dct_watermark import WatermarkParams, embed_watermark_frames, detect_watermark_frames


def hamming74_encode(bits: np.ndarray) -> np.ndarray:
	"""Encode bits using Hamming(7,4). Input length must be a multiple of 4.
	Returns array length = len(bits) * 7 / 4.
	"""
	assert bits.ndim == 1
	assert bits.dtype in (np.int8, np.int32, np.int64)
	assert len(bits) % 4 == 0, "Input length must be a multiple of 4"
	bits = bits.astype(np.int8)
	# Positions (1-indexed): [p1, p2, d1, p4, d2, d3, d4]
	encoded: List[int] = []
	for i in range(0, len(bits), 4):
		d1, d2, d3, d4 = [int(x) & 1 for x in bits[i:i+4]]
		p1 = (d1 ^ d2 ^ d4) & 1
		p2 = (d1 ^ d3 ^ d4) & 1
		p4 = (d2 ^ d3 ^ d4) & 1
		cw = [p1, p2, d1, p4, d2, d3, d4]
		encoded.extend(cw)
	return np.asarray(encoded, dtype=np.int8)


def hamming74_decode_from_scores(scores: np.ndarray) -> np.ndarray:
	"""Decode Hamming(7,4) from per-bit scores (signed, >=0 -> 1).
	Returns recovered data bits as int8.
	"""
	assert scores.ndim == 1
	assert len(scores) % 7 == 0, "Scores length must be a multiple of 7"
	bits_hard = (scores >= 0).astype(np.int8)
	decoded: List[int] = []
	for i in range(0, len(bits_hard), 7):
		c = bits_hard[i:i+7].tolist()
		# Syndrome s (binary as integer 1..7). Parity positions 1,2,4
		p1 = (c[0] ^ c[2] ^ c[4] ^ c[6]) & 1
		p2 = (c[1] ^ c[2] ^ c[5] ^ c[6]) & 1
		p4 = (c[3] ^ c[4] ^ c[5] ^ c[6]) & 1
		s = (p4 << 2) | (p2 << 1) | p1
		if s != 0 and 1 <= s <= 7:
			# Flip bit at position s (1-indexed)
			c[s - 1] ^= 1
		# Extract data bits at positions 3,5,6,7
		d1, d2, d3, d4 = c[2], c[4], c[5], c[6]
		decoded.extend([d1, d2, d3, d4])
	return np.asarray(decoded, dtype=np.int8)


def embed_watermark_frames_ecc(frames: List[np.ndarray], message_bits: np.ndarray, params: WatermarkParams, scheme: str = 'h74') -> Tuple[List[np.ndarray], WatermarkParams]:
	"""Encode message with ECC, adjust params.bits accordingly, and embed.
	Returns (frames_with_wm, new_params).
	"""
	if scheme == 'h74':
		assert len(message_bits) % 4 == 0, "For Hamming(7,4), message length must be multiple of 4"
		code_bits = hamming74_encode(message_bits)
	else:
		raise ValueError("Unsupported ECC scheme")
	new_params = replace(params, bits=int(len(code_bits)))
	wm_frames = embed_watermark_frames(frames, code_bits, new_params)
	return wm_frames, new_params


def detect_watermark_frames_ecc(frames: List[np.ndarray], params: WatermarkParams, scheme: str = 'h74') -> np.ndarray:
	"""Detect codeword scores and decode to message bits using ECC.
	Returns decoded bits as int8.
	"""
	if scheme != 'h74':
		raise ValueError("Unsupported ECC scheme")
	code_scores = detect_watermark_frames(frames, params)
	decoded = hamming74_decode_from_scores(code_scores)
	return decoded


