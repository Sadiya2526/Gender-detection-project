import csv
import math
import pickle
from collections import Counter, defaultdict
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "gender_dataset.csv"
MODEL_PATH = BASE_DIR / "model" / "gender_model.pkl"


FALLBACK_ROWS = [
    ("Aarav", "Male"),
    ("Arjun", "Male"),
    ("Dev", "Male"),
    ("Kabir", "Male"),
    ("Rahul", "Male"),
    ("Rohan", "Male"),
    ("Vikram", "Male"),
    ("Aditya", "Male"),
    ("Neha", "Female"),
    ("Priya", "Female"),
    ("Ananya", "Female"),
    ("Kavya", "Female"),
    ("Sneha", "Female"),
    ("Pooja", "Female"),
    ("Riya", "Female"),
    ("Aisha", "Female"),
]


def normalize_name(name):
    return "".join(ch.lower() for ch in name.strip() if ch.isalpha())


def features(name):
    clean = normalize_name(name)
    if not clean:
        return []

    values = [
        f"first={clean[0]}",
        f"last={clean[-1]}",
        f"len={min(len(clean), 10)}",
    ]

    if len(clean) >= 2:
        values.append(f"last2={clean[-2:]}")
        values.append(f"first2={clean[:2]}")
    if len(clean) >= 3:
        values.append(f"last3={clean[-3:]}")

    return values


def load_rows(path=DATASET_PATH):
    if not path.exists() or path.stat().st_size == 0:
        return FALLBACK_ROWS

    with path.open(newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        if not reader.fieldnames:
            return FALLBACK_ROWS

        normalized = {field.strip().lower(): field for field in reader.fieldnames}
        name_key = normalized.get("name")
        gender_key = normalized.get("gender")
        if not name_key or not gender_key:
            raise ValueError("CSV must contain 'name' and 'gender' columns.")

        rows = []
        for row in reader:
            name = (row.get(name_key) or "").strip()
            gender = (row.get(gender_key) or "").strip().title()
            if name and gender:
                rows.append((name, gender))

    return rows or FALLBACK_ROWS


def train(rows):
    label_counts = Counter()
    feature_counts = defaultdict(Counter)
    vocabulary = set()

    for name, label in rows:
        label_counts[label] += 1
        for feature in features(name):
            feature_counts[label][feature] += 1
            vocabulary.add(feature)

    if not label_counts:
        raise ValueError("No training rows found.")

    return {
        "label_counts": dict(label_counts),
        "feature_counts": {label: dict(counts) for label, counts in feature_counts.items()},
        "vocabulary": sorted(vocabulary),
    }


def predict(model, name):
    name_features = features(name)
    if not name_features:
        raise ValueError("Please enter a valid name.")

    labels = model["label_counts"]
    feature_counts = model["feature_counts"]
    vocabulary_size = max(len(model["vocabulary"]), 1)
    total_labels = sum(labels.values())
    scores = {}

    for label, label_count in labels.items():
        score = math.log(label_count / total_labels)
        total_features = sum(feature_counts.get(label, {}).values())
        denominator = total_features + vocabulary_size

        for feature in name_features:
            count = feature_counts.get(label, {}).get(feature, 0)
            score += math.log((count + 1) / denominator)

        scores[label] = score

    best_label = max(scores, key=scores.get)
    exp_scores = {label: math.exp(score - max(scores.values())) for label, score in scores.items()}
    confidence = exp_scores[best_label] / sum(exp_scores.values())

    return best_label, round(confidence * 100, 2)


def save_model(model, path=MODEL_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as model_file:
        pickle.dump(model, model_file)


def load_model(path=MODEL_PATH):
    if not path.exists() or path.stat().st_size == 0:
        model = train(load_rows())
        save_model(model, path)
        return model

    with path.open("rb") as model_file:
        return pickle.load(model_file)


if __name__ == "__main__":
    training_rows = load_rows()
    trained_model = train(training_rows)
    save_model(trained_model)
    print(f"Model trained with {len(training_rows)} rows and saved to {MODEL_PATH}")
