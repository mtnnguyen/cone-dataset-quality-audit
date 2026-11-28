"""Find byte-identical images shared across YOLO dataset splits, offline."""
import argparse
import hashlib
import json
from pathlib import Path

SPLITS = ("train", "valid", "test")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def audit(root):
    groups = {}
    counts = {}
    for split in SPLITS:
        folder = root / split / "images"
        if not folder.is_dir():
            raise ValueError(f"Missing image directory: {folder}")
        counts[split] = 0
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            counts[split] += 1
            groups.setdefault(digest, []).append((split, path.relative_to(root).as_posix()))
    leaks = [{"sha256": digest, "images": [path for _, path in entries]}
             for digest, entries in sorted(groups.items())
             if len({split for split, _ in entries}) > 1]
    return {"image_counts": counts, "cross_split_groups": leaks}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    try:
        result = audit(args.dataset)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Audit failed: {error}\n")
    print(json.dumps(result, indent=2))
    return 1 if result["cross_split_groups"] else 0

if __name__ == "__main__":
    raise SystemExit(main())
