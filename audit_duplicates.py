import csv
import json
import math
from collections import Counter
from getpass import getpass

from roboflow import Roboflow

# Read-only connection
api_key = getpass("Enter your Roboflow API key: ")
rf = Roboflow(api_key=api_key)
project = rf.workspace().project("cone-detection-v7sp1")

# Retrieve all images with our benchmark tag
images = []

for page in project.search_all(
    tag="classifier-benchmark",
    limit=100,
    fields=["id", "name", "split", "embedding"]
):
    images.extend(page)

# Verify the original split counts
counts = Counter(img["split"] for img in images)

print(f"\nTotal images: {len(images)}")
print(f"Split counts: {dict(counts)}")

expected = {"train": 200, "valid": 50, "test": 50}

if dict(counts) != expected:
    raise SystemExit(
        "STOP: Split counts do not match 200/50/50."
    )

# Convert each embedding into a unit vector
def normalize(embedding):
    if isinstance(embedding, str):
        embedding = json.loads(embedding)

    if isinstance(embedding, dict):
        embedding = next(
            (
                embedding[key]
                for key in ("vector", "embedding", "values")
                if key in embedding
            ),
            None
        )

    if not isinstance(embedding, (list, tuple)):
        raise ValueError(
            f"Unexpected embedding format: {type(embedding).__name__}"
        )

    vector = [float(value) for value in embedding]
    magnitude = math.sqrt(sum(value ** 2 for value in vector))

    if magnitude == 0:
        raise ValueError("Encountered an empty embedding")

    return [value / magnitude for value in vector]


records = [
    (image, normalize(image["embedding"]))
    for image in images
]

# Compare images from different splits only
pairs = []

for i, (image_a, vector_a) in enumerate(records):
    for image_b, vector_b in records[i + 1:]:

        if image_a["split"] == image_b["split"]:
            continue

        if len(vector_a) != len(vector_b):
            raise ValueError("Embedding dimensions do not match")

        similarity = sum(
            a * b for a, b in zip(vector_a, vector_b)
        )

        pairs.append((similarity, image_a, image_b))

# Highest similarity first
pairs.sort(key=lambda pair: pair[0], reverse=True)

# Save the top 100 suspicious pairs locally
with open(
    "top_100_cross_split_pairs.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:
    writer = csv.writer(file)

    writer.writerow([
        "Similarity",
        "Image A",
        "Split A",
        "Image B",
        "Split B",
        "Exact Filename Match"
    ])

    for score, a, b in pairs[:100]:
        writer.writerow([
            round(score, 5),
            a["name"],
            a["split"],
            b["name"],
            b["split"],
            a["name"].lower() == b["name"].lower()
        ])

print("\nTop 10 most similar cross-split pairs:\n")

for score, a, b in pairs[:10]:
    print(
        f"{score:.4f} | "
        f"{a['name']} ({a['split']}) <-> "
        f"{b['name']} ({b['split']})"
    )

print("\nSaved: top_100_cross_split_pairs.csv")