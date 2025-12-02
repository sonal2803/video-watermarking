import os
import json
from urllib.request import urlretrieve


SAMPLES = {
	# Small public sample MP4s (placeholders). Replace with curated list if desired.
	"drumming": [
		("https://filesamples.com/samples/video/mp4/sample_640x360.mp4", "sample1.mp4"),
	],
	"dancing": [
		("https://filesamples.com/samples/video/mp4/sample_960x400_ocean_with_audio.mp4", "sample2.mp4"),
	],
}


def main(out_root: str = "data/kinetics_subset"):
	os.makedirs(out_root, exist_ok=True)
	manifest = {"videos": []}
	for cls, items in SAMPLES.items():
		cls_dir = os.path.join(out_root, cls)
		os.makedirs(cls_dir, exist_ok=True)
		for url, name in items:
			out_path = os.path.join(cls_dir, name)
			if not os.path.exists(out_path):
				print(f"Downloading {url} -> {out_path}")
				urlretrieve(url, out_path)
			manifest["videos"].append({"path": out_path})
	man_path = os.path.join(out_root, "manifest.json")
	with open(man_path, 'w', encoding='utf-8') as f:
		json.dump(manifest, f, indent=2)
	print(f"Wrote manifest: {man_path}")


if __name__ == "__main__":
	main()


