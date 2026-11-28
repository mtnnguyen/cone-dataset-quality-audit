# Cone Dataset Quality Audit

Python tools for detecting potential duplicate images across dataset splits and validating YOLO object detection annotations.

## Features

- Detect visually similar images across train, validation, and test splits using image embeddings and cosine similarity.
- Identify potential data leakage before model training.
- Validate YOLO annotation files and class mappings.
- Generate annotated image previews for manual inspection.

## Tools

### Duplicate Detection
`audit_duplicates.py`

Retrieves image embeddings from Roboflow, compares images across different dataset splits, and exports the most similar pairs to a CSV for manual review.

### YOLO Annotation Checker
`spot_check_yolo_v7.py`

Checks exported YOLO annotations for formatting issues and generates image previews with bounding boxes.

## Setup

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the duplicate audit:

```bash
python audit_duplicates.py
```

Run the annotation checker:

```bash
python spot_check_yolo_v7.py path/to/extracted/dataset
```
## Offline exact duplicate audit

With Python 3.11+ (no additional packages), run:

```bash
python audit_exact_duplicates.py path/to/extracted/dataset
python -m unittest test_audit_exact_duplicates -v
```

The audit hashes image files in train/valid/test and prints JSON containing counts and cross-split groups. Exit 0 means no exact duplicates found, 1 means leakage candidates found, and 2 means an input/read error. It never modifies the dataset. It detects byte-identical copies even when renamed, not resized or re-encoded images; use the embedding audit for near duplicates. Tests use synthetic byte fixtures, not actual cone images.
