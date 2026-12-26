from pathlib import Path
from collections import Counter
import math
import random
import re

def words(text):
    return set(re.findall(r"[^\W_]+", text.lower()))

folder = Path(__file__).parent
letters = {"spam": [], "ham": []}

for label in letters:
    for path in sorted((folder / label).iterdir()):
        if path.is_file() and not path.name.startswith("."):
            letters[label].append(path.read_text(encoding="utf-8", errors="ignore"))

train = []
test = []
random_generator = random.Random(42)

for label in letters:
    random_generator.shuffle(letters[label])
    border = int(len(letters[label]) * 0.8)

    train += [(text, label) for text in letters[label][:border]]
    test += [(text, label) for text in letters[label][border:]]

counts = {"spam": Counter(), "ham": Counter()}
sizes = {"spam": 0, "ham": 0}

for text, label in train:
    counts[label].update(words(text))
    sizes[label] += 1

def classify(email):
    scores = {}
    for label in ("spam", "ham"):
        score = math.log(sizes[label] / len(train))

        for word in words(email):
            probability = (counts[label][word] + 1) / (sizes[label] + 2)
            score += math.log(probability)

        scores[label] = score

    return "spam" if scores["spam"] > scores["ham"] else "ham"

tp = tn = fp = fn = 0
for text, actual in test:
    predicted = classify(text)

    if actual == "spam" and predicted == "spam":
        tp += 1
    elif actual == "ham" and predicted == "ham":
        tn += 1
    elif actual == "ham":
        fp += 1
    else:
        fn += 1

print(f"Accuracy:    {(tp + tn) / len(test):.3f}")
print(f"Sensitivity: {tp / (tp + fn):.3f}")
print(f"Specificity: {tn / (tn + fp):.3f}")