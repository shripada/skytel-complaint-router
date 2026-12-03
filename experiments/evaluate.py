"""Lesson 5: how good is the model the app ships (8-bit ONNX), beyond one accuracy number?
Run from the repo root:
  uv run --python 3.12 --with onnxruntime --with tokenizers --with scikit-learn --with numpy python experiments/evaluate.py
"""
import csv, json, random
from math import comb
import numpy as np, onnxruntime
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from tokenizers import Tokenizer

QUEUES = ["network", "mobile_data", "recharge_plan", "billing", "sim_porting", "broadband", "customer_care"]

def read(name):
    rows = list(csv.DictReader(open(f"data/{name}", encoding="utf-8")))
    return [r["text"] for r in rows], [r["queue"] for r in rows]

train_x, train_y = read("train.csv")
test_x, test_y = read("test.csv")
session = onnxruntime.InferenceSession("model/onnx/model_quantized.onnx")
tokenizer = Tokenizer.from_file("model/tokenizer.json")
tokenizer.enable_truncation(64)
tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

def predict(texts, batch):
    out = []
    for s in range(0, len(texts), batch):
        e = tokenizer.encode_batch(texts[s:s + batch])
        logits = session.run(["logits"], {"input_ids": np.array([x.ids for x in e], dtype=np.int64),
                                          "attention_mask": np.array([x.attention_mask for x in e], dtype=np.int64)})[0]
        out.append(np.exp(logits - logits.max(1, keepdims=True)))
    p = np.vstack(out)
    return p / p.sum(1, keepdims=True)

truth = np.array(test_y)
for batch in (64, 1):   # the notebook scores 64 at a time; the app's single-complaint view sends one
    p = predict(test_x, batch)
    answers = np.array(QUEUES)[p.argmax(1)]
    print(f"8-bit accuracy, batch {batch}: {(answers == truth).mean():.1%} ({(answers == truth).sum()}/350)")
conf, right = p.max(1), answers == truth   # from here on: one complaint at a time

print("\nRecall / precision per queue")
for q in QUEUES:
    print(f"  {q:14} recall {(answers[truth == q] == q).mean():4.0%}  precision {(truth[answers == q] == q).mean():4.0%}  predicted {(answers == q).sum()}")
print("\nConfusion (rows = correct, columns = predicted)", QUEUES)
for q in QUEUES: print(f"  {q:14}", [int(((truth == q) & (answers == a)).sum()) for a in QUEUES])

print("\nThreshold: flagged / wrong answers flagged / wrong answers let through")
for t in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99):
    flagged = conf < t
    print(f"  {t:4}  flagged {flagged.sum():3}  caught {(flagged & ~right).sum():2} of {(~right).sum()}  missed {(~flagged & ~right).sum():2}  accuracy unflagged {right[~flagged].mean():.1%}")
print("\nConfidence bands (how often it is right)")
for lo, hi in ((0, .6), (.6, .9), (.9, .97), (.97, 1.01)):
    m = (conf >= lo) & (conf < hi)
    print(f"  {lo}-{hi}: n {m.sum()}, mean confidence {conf[m].mean():.1%}, right {right[m].mean():.1%}")

print("\nWrong answers, most confident first")
for i in sorted(np.where(~right)[0], key=lambda i: -conf[i]):
    print(f"  {conf[i]:.3f}  {truth[i]} -> {answers[i]}: {test_x[i]}")

cv = CountVectorizer(lowercase=True, ngram_range=(1, 2))
nb = MultinomialNB().fit(cv.fit_transform(train_x), train_y).predict(cv.transform(test_x))
nb_right = nb == truth
a, b = int((right & ~nb_right).sum()), int((~right & nb_right).sum())
print(f"\nNaive Bayes {nb_right.mean():.1%}. Only DistilBERT right {a}, only NB right {b}, both wrong {(~right & ~nb_right).sum()}")
n = a + b
print("exact McNemar p =", round(min(1, 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n), 4))

# 95% interval for accuracy on 350 complaints (Wilson)
k, n, z = right.sum(), 350, 1.96
c = (k / n + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n)) / (1 + z * z / n)
print(f"95% interval {c - h:.1%} to {c + h:.1%}")

# Near-duplicates: is any test complaint almost the same as a training one?
tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
tr = tf.fit_transform(train_x); sim = (tf.transform(test_x) @ tr.T).toarray()
near = sim.max(1)
print("\nNearest training complaint (tf-idf cosine): share over .9/.8/.7/.6:", [int((near > t).sum()) for t in (.9, .8, .7, .6)])
for t in (.6, .5): print(f"  accuracy where nearest > {t}: {right[near > t].mean():.1%} (n {(near > t).sum()}), otherwise {right[near <= t].mean():.1%}")
for i in np.argsort(-near)[:15]: print(f"  {near[i]:.2f}  {test_x[i]}  <-  {train_x[sim[i].argmax()]}")

json.dump([[round(float(c), 4), int(r)] for c, r in zip(conf, right)], open("experiments/confidences.json", "w"))
