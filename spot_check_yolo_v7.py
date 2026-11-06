r"""Read-only audit and visual spot-check of an exported Roboflow YOLO dataset.

Example (PowerShell):
    python .\spot_check_yolo_v7.py "C:\Users\ngmar\Downloads\cone-detection-7"

Requires Pillow and PyYAML. The export's images, labels, and data.yaml are
never modified. Only a separate sibling folder of preview images is created.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageOps


SPLITS = ("train", "valid", "test")
EXPECTED_COUNTS = {"train": 600, "valid": 50, "test": 50}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
COLORS = ("#28a1ff", "#ff9f2a", "#ff5b6e", "#f1d539", "#b274ff")


def read_classes(config_path: Path) -> list[str]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    names = config["names"]
    if isinstance(names, dict):
        names = [value for _, value in sorted(names.items(), key=lambda pair: int(pair[0]))]
    if not isinstance(names, list) or not all(isinstance(x, str) for x in names):
        raise ValueError("data.yaml does not contain a valid class names list")
    if int(config["nc"]) != len(names):
        raise ValueError("data.yaml nc does not match the number of class names")
    return names


def read_boxes(label_path: Path, class_names: list[str]) -> tuple[list[tuple], list[str]]:
    boxes = []
    problems = []
    if not label_path.is_file():
        return boxes, ["missing annotation .txt file"]

    for line_number, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        parts = raw_line.split()
        if not parts:
            continue
        if len(parts) != 5:
            problems.append(f"line {line_number}: expected five YOLO fields, got {len(parts)}")
            continue
        try:
            class_number = int(parts[0])
            cx, cy, width, height = (float(value) for value in parts[1:])
        except ValueError:
            problems.append(f"line {line_number}: invalid class or coordinates")
            continue
        if not (0 <= class_number < len(class_names)):
            problems.append(f"line {line_number}: class ID {class_number} is out of range")
            continue
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1):
            problems.append(f"line {line_number}: invalid normalized bounding box")
            continue
        if cx - width / 2 < -0.001 or cx + width / 2 > 1.001 or cy - height / 2 < -0.001 or cy + height / 2 > 1.001:
            problems.append(f"line {line_number}: box extends outside image")
        boxes.append((class_number, cx, cy, width, height))
    return boxes, problems


def draw_preview(image_path: Path, boxes: list[tuple], names: list[str], target: Path) -> None:
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    draw = ImageDraw.Draw(image)
    iw, ih = image.size
    stroke = max(2, round(min(iw, ih) / 200))
    for class_id, cx, cy, bw, bh in boxes:
        x1, y1 = (cx - bw / 2) * iw, (cy - bh / 2) * ih
        x2, y2 = (cx + bw / 2) * iw, (cy + bh / 2) * ih
        color = COLORS[class_id % len(COLORS)]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=stroke)
        caption = names[class_id]
        text_box = draw.textbbox((0, 0), caption)
        tw, th = text_box[2] - text_box[0] + 8, text_box[3] - text_box[1] + 6
        tx, ty = max(0, round(x1)), max(0, round(y1) - th)
        draw.rectangle((tx, ty, tx + tw, ty + th), fill=color)
        draw.text((tx + 4, ty + 2), caption, fill="black")
    image.save(target, quality=95)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Folder containing data.yaml, train/, valid/, and test/")
    parser.add_argument("--per-split", type=int, default=5, help="Number of previews per split (default: 5)")
    parser.add_argument("--seed", type=int, default=670, help="Random seed; change this for fresh samples")
    args = parser.parse_args()

    root = args.dataset.expanduser().resolve()
    if not (root / "data.yaml").is_file():
        parser.error(f"Couldn't find data.yaml inside {root}. Point to the extracted ZIP folder.")
    names = read_classes(root / "data.yaml")
    output = root.parent / f"{root.name}_spotcheck_previews"
    output.mkdir(exist_ok=True)
    rng = random.Random(args.seed)
    report = [f"Dataset: {root}", f"Class mapping: {dict(enumerate(names))}", ""]
    problem_count = 0

    for split in SPLITS:
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        if not image_dir.is_dir() or not label_dir.is_dir():
            parser.error(f"Couldn't find {split}/images or {split}/labels in {root}.")
        images = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
        report.append(f"{split.upper()}: {len(images)} images (expected {EXPECTED_COUNTS[split]})")
        if len(images) != EXPECTED_COUNTS[split]:
            report.append("  WARNING: split count differs from the v7 screenshot")

        audits = []
        for image_path in images:
            boxes, problems = read_boxes(label_dir / f"{image_path.stem}.txt", names)
            audits.append((image_path, boxes))
            for issue in problems:
                problem_count += 1
                report.append(f"  ISSUE {image_path.name}: {issue}")

        # Include some of the smallest boxes to focus on far-away cones.
        candidates = [(p, boxes) for p, boxes in audits if boxes]
        by_smallest_box = sorted(
            candidates,
            key=lambda item: min(box[3] * box[4] for box in item[1]),
        )
        prioritize = min(2, args.per_split)
        chosen = by_smallest_box[:prioritize]
        remaining = [entry for entry in audits if entry[0] not in {item[0] for item in chosen}]
        chosen += rng.sample(remaining, k=min(max(0, args.per_split - len(chosen)), len(remaining)))

        for index, (image_path, boxes) in enumerate(chosen, 1):
            destination = output / f"{split}_{index:02d}_{image_path.stem}.jpg"
            draw_preview(image_path, boxes, names, destination)
            report.append(f"  PREVIEW {destination.name} ({len(boxes)} boxes)")
        report.append("")

    report.append(f"Label-format issues: {problem_count}")
    report.append("Note: Zero boxes can be valid for images without cones; examine visually.")
    (output / "audit_summary.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"\nOpen this folder to review all 15 previews: {output}")
    print("The original exported images, annotations, and YAML were not changed.")


if __name__ == "__main__":
    main()
