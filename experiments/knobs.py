"""Lesson 4: the notebook's training recipe with one knob changed at a time. Accuracy is measured after every pass.
Run from the repo root:  HF_HUB_OFFLINE=1 uv run --python 3.12 --with torch --with transformers --with numpy python experiments/knobs.py
"""
import csv, random, time
import numpy as np, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

QUEUES = ["network", "mobile_data", "recharge_plan", "billing", "sim_porting", "broadband", "customer_care"]
BASE = "distilbert-base-uncased"
device = "mps" if torch.backends.mps.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(BASE)

def read(name):
    rows = list(csv.DictReader(open(f"data/{name}", encoding="utf-8")))
    return [r["text"] for r in rows], [QUEUES.index(r["queue"]) for r in rows]

train_x, train_y = read("train.csv")
test_x, test_y = read("test.csv")
encode = lambda texts: tokenizer(texts, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)

def run(label, lr=5e-5, batch=16, passes=4, seed=0):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=7).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    pairs = list(zip(train_x, train_y)); losses, accuracies = [], []; start = time.time(); first = None
    for _ in range(passes):
        model.train(); random.shuffle(pairs); total = 0
        for s in range(0, len(pairs), batch):
            b = pairs[s:s + batch]
            loss = model(**encode([x for x, _ in b]), labels=torch.tensor([y for _, y in b]).to(device)).loss
            first = loss.item() if first is None else first
            optimizer.zero_grad(); loss.backward(); optimizer.step(); total += loss.item() * len(b)
        losses.append(round(total / len(pairs), 3))
        model.eval(); answers = []
        with torch.no_grad():
            for s in range(0, len(test_x), 64): answers += model(**encode(test_x[s:s + 64])).logits.argmax(-1).tolist()
        accuracies.append(round(100 * np.mean(np.array(answers) == np.array(test_y)), 1))
    print(f"RESULT {label} seed {seed} | first-batch loss {first:.3f} | loss {losses} | test acc {accuracies} | {time.time()-start:.0f}s", flush=True)

for seed in (0, 1, 2):
    run("lr 5e-5 (notebook)", seed=seed)
    run("lr 1e-6", lr=1e-6, seed=seed)
    run("lr 1e-3", lr=1e-3, seed=seed)
    run("batch 64", batch=64, seed=seed)
