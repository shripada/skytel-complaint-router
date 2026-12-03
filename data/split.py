"""Turn data/raw/<queue>.txt (one complaint per line) into train.csv and test.csv.

50 complaints per queue go to the test set; the rest go to training.
Run from the repo root:  python data/split.py
"""
import csv
import random
from pathlib import Path

QUEUES = ["network", "mobile_data", "recharge_plan", "billing", "sim_porting", "broadband", "customer_care"]
TEST_PER_QUEUE = 50
random.seed(20261201)

data_folder = Path(__file__).parent
train_rows, test_rows = [], []
seen_texts = set()
for queue in QUEUES:
    complaints = []
    for line in (data_folder / "raw" / f"{queue}.txt").read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text and text.lower() not in seen_texts:
            seen_texts.add(text.lower())
            complaints.append(text)
    random.shuffle(complaints)
    test_rows += [(text, queue) for text in complaints[:TEST_PER_QUEUE]]
    train_rows += [(text, queue) for text in complaints[TEST_PER_QUEUE:]]

random.shuffle(train_rows)
random.shuffle(test_rows)
for name, rows in [("train.csv", train_rows), ("test.csv", test_rows)]:
    with open(data_folder / name, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["text", "queue"])
        writer.writerows(rows)
    print(name, len(rows))
