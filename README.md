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