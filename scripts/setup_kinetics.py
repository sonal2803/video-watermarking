import os
import zipfile
import json
import argparse
from pathlib import Path


def extract_and_setup(zip_path: str, output_dir: str = "data/kinetics_full", max_videos_per_class: int = 10):
	"""Extract Kinetics zip and create a manageable subset manifest."""
	
	# Extract zip
	print(f"Extracting {zip_path} to {output_dir}...")
	os.makedirs(output_dir, exist_ok=True)
	
	with zipfile.ZipFile(zip_path, 'r') as zip_ref:
		zip_ref.extractall(output_dir)
	
	# Find video files and create manifest
	manifest = {"videos": []}
	video_count = 0
	class_counts = {}
	
	# Walk through extracted files
	for root, dirs, files in os.walk(output_dir):
		for file in files:
			if file.lower().endswith(('.mp4', '.avi', '.mov')):
				# Extract class from path (assuming structure like class/video.mp4)
				rel_path = os.path.relpath(os.path.join(root, file), output_dir)
				class_name = rel_path.split(os.sep)[0] if os.sep in rel_path else "unknown"
				
				# Limit videos per class
				if class_name not in class_counts:
					class_counts[class_name] = 0
				
				if class_counts[class_name] < max_videos_per_class:
					manifest["videos"].append({"path": os.path.join(output_dir, rel_path)})
					class_counts[class_name] += 1
					video_count += 1
				
				# Stop if we have enough videos
				if video_count >= 100:  # Reasonable subset size
					break
		
		if video_count >= 100:
			break
	
	# Write manifest
	manifest_path = os.path.join(output_dir, "manifest.json")
	with open(manifest_path, 'w', encoding='utf-8') as f:
		json.dump(manifest, f, indent=2)
	
	print(f"Created manifest with {len(manifest['videos'])} videos")
	print(f"Classes found: {list(class_counts.keys())}")
	print(f"Manifest saved to: {manifest_path}")
	return manifest_path


def main():
	parser = argparse.ArgumentParser(description="Extract Kinetics dataset and create subset manifest")
	parser.add_argument("--zip_path", type=str, help="Path to Kinetics zip file")
	parser.add_argument("--output_dir", type=str, default="data/kinetics_full", help="Output directory")
	parser.add_argument("--max_per_class", type=int, default=10, help="Max videos per class")
	args = parser.parse_args()
	
	if not args.zip_path:
		# Try common Downloads locations
		downloads_paths = [
			os.path.expanduser("~/Downloads"),
			"C:/Users/sonalpanda/Downloads",
			"C:/Users/sonalpanda/Desktop"
		]
		
		for downloads_dir in downloads_paths:
			if os.path.exists(downloads_dir):
				for file in os.listdir(downloads_dir):
					if file.lower().endswith('.zip') and ('kinetics' in file.lower() or 'video' in file.lower()):
						args.zip_path = os.path.join(downloads_dir, file)
						print(f"Found zip file: {args.zip_path}")
						break
				if args.zip_path:
					break
		
		if not args.zip_path:
			print("No Kinetics zip file found in Downloads. Please specify --zip_path")
			return
	
	if not os.path.exists(args.zip_path):
		print(f"Zip file not found: {args.zip_path}")
		return
	
	manifest_path = extract_and_setup(args.zip_path, args.output_dir, args.max_per_class)
	print(f"\nSetup complete! Use: KineticsSubset('{manifest_path}')")


if __name__ == "__main__":
	main()
