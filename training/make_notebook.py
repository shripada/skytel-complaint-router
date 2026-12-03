"""Writes training/train.ipynb. Edit the cells here, then run:  python training/make_notebook.py"""
from pathlib import Path

import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# SkyTel Complaint Router: training notebook

The same recipe as Lab W08-B, with different data: 7 complaint queues instead of positive/negative.

1. Load the made-up complaints
2. Naïve Bayes, the baseline to beat
3. Fine-tune DistilBERT
4. Compare the two on the test set
5. Export to ONNX and shrink to 8-bit numbers
6. Save the files the web app loads

Runs on Google Colab (free GPU) or a laptop. On Colab, first upload the `data/` folder and run the install line.
""")

code("""
# On Colab only:
# !pip install -q transformers onnx onnxruntime scikit-learn
""")

md("## 1. Load the complaints")

code("""
import csv
from pathlib import Path

data_folder = Path("../data") if Path("../data/train.csv").exists() else Path("data")

def read_complaints(file_name):
    with open(data_folder / file_name, encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return [row["text"] for row in rows], [row["queue"] for row in rows]

train_texts, train_queues = read_complaints("train.csv")
test_texts, test_queues = read_complaints("test.csv")

queue_names = ["network", "mobile_data", "recharge_plan", "billing", "sim_porting", "broadband", "customer_care"]
queue_to_id = {queue: queue_id for queue_id, queue in enumerate(queue_names)}

print(len(train_texts), "training complaints,", len(test_texts), "test complaints")
for queue in queue_names:
    print(f"  {queue:14} train {train_queues.count(queue):4}   test {test_queues.count(queue):3}")
print()
print(train_texts[0], "->", train_queues[0])
""")

md("## 2. Naïve Bayes: the baseline to beat")

code("""
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

word_counter = CountVectorizer(lowercase=True, ngram_range=(1, 2))
train_word_counts = word_counter.fit_transform(train_texts)
test_word_counts = word_counter.transform(test_texts)

naive_bayes = MultinomialNB()
naive_bayes.fit(train_word_counts, train_queues)
naive_bayes_answers = list(naive_bayes.predict(test_word_counts))

def accuracy(answers, correct_queues):
    right = sum(answer == correct for answer, correct in zip(answers, correct_queues))
    return right / len(correct_queues)

naive_bayes_accuracy = accuracy(naive_bayes_answers, test_queues)
print(f"Naïve Bayes accuracy: {naive_bayes_accuracy:.1%}")
""")

md("""
## 3. Fine-tune DistilBERT

Start from `distilbert-base-uncased`, which knows English but nothing about telecom. Put a new top layer
with 7 outputs on it, one per queue, and train on our complaints for a few passes.
""")

code("""
import random

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

random.seed(0); np.random.seed(0); torch.manual_seed(0)

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
print("Training on", device)

base_model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(base_model_name)
model = AutoModelForSequenceClassification.from_pretrained(
    base_model_name,
    num_labels=len(queue_names),
    id2label=dict(enumerate(queue_names)),
    label2id=queue_to_id,
).to(device)
""")

code("""
import time

passes_over_data = 4
batch_size = 16
max_tokens = 64
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)

train_pairs = list(zip(train_texts, train_queues))
start_time = time.time()
for pass_number in range(1, passes_over_data + 1):
    model.train()
    random.shuffle(train_pairs)
    total_loss = 0.0
    for start in range(0, len(train_pairs), batch_size):
        batch = train_pairs[start:start + batch_size]
        tokens = tokenizer([text for text, _ in batch], padding=True, truncation=True,
                           max_length=max_tokens, return_tensors="pt").to(device)
        correct_ids = torch.tensor([queue_to_id[queue] for _, queue in batch]).to(device)
        loss = model(**tokens, labels=correct_ids).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch)
    print(f"pass {pass_number}: average loss {total_loss / len(train_pairs):.3f}")
print(f"Training took {time.time() - start_time:.0f} seconds")
""")

md("## 4. Compare the two on the test set")

code("""
def bert_answers(texts):
    model.eval()
    answers = []
    with torch.no_grad():
        for start in range(0, len(texts), 64):
            tokens = tokenizer(texts[start:start + 64], padding=True, truncation=True,
                               max_length=max_tokens, return_tensors="pt").to(device)
            best_ids = model(**tokens).logits.argmax(dim=-1).tolist()
            answers += [queue_names[queue_id] for queue_id in best_ids]
    return answers

fine_tuned_answers = bert_answers(test_texts)
fine_tuned_accuracy = accuracy(fine_tuned_answers, test_queues)
print(f"Naïve Bayes          {naive_bayes_accuracy:.1%}")
print(f"Fine-tuned DistilBERT {fine_tuned_accuracy:.1%}")
print()
print("Accuracy per queue (Naïve Bayes, DistilBERT):")
for queue in queue_names:
    positions = [i for i, correct in enumerate(test_queues) if correct == queue]
    nb_right = sum(naive_bayes_answers[i] == queue for i in positions) / len(positions)
    bert_right = sum(fine_tuned_answers[i] == queue for i in positions) / len(positions)
    print(f"  {queue:14} {nb_right:5.0%}  {bert_right:5.0%}")
""")

code("""
print("Complaints where the two models disagree:\\n")
shown = 0
for text, correct, nb_answer, bert_answer in zip(test_texts, test_queues, naive_bayes_answers, fine_tuned_answers):
    if nb_answer != bert_answer and shown < 12:
        shown += 1
        print(text)
        print(f"   correct: {correct:14} Naïve Bayes: {nb_answer:14} DistilBERT: {bert_answer}\\n")
""")

md("## 5. Export to ONNX and shrink to 8-bit numbers")

code("""
import os

from onnxruntime.quantization import QuantType, quantize_dynamic

model_folder = Path("../model") if Path("../data/train.csv").exists() else Path("model")
onnx_folder = model_folder / "onnx"
onnx_folder.mkdir(parents=True, exist_ok=True)

model.to("cpu").eval()
model.config.use_cache = False
model.config.architectures = ["DistilBertForSequenceClassification"]
tokenizer.save_pretrained(model_folder)
model.config.save_pretrained(model_folder)

example = tokenizer(["no signal at home since monday"], return_tensors="pt")
full_size_path = onnx_folder / "model.onnx"
torch.onnx.export(
    model,
    (example["input_ids"], example["attention_mask"]),
    str(full_size_path),
    input_names=["input_ids", "attention_mask"],
    output_names=["logits"],
    dynamic_axes={"input_ids": {0: "batch", 1: "tokens"},
                  "attention_mask": {0: "batch", 1: "tokens"},
                  "logits": {0: "batch"}},
    opset_version=17,
    dynamo=False,
)

shrunk_path = onnx_folder / "model_quantized.onnx"
quantize_dynamic(str(full_size_path), str(shrunk_path), weight_type=QuantType.QInt8)

print(f"32-bit ONNX: {os.path.getsize(full_size_path) / 1e6:.0f} MB")
print(f" 8-bit ONNX: {os.path.getsize(shrunk_path) / 1e6:.0f} MB")
""")

md("Check the shrunk model on the test set. It should lose no more than a point or two.")

code("""
import onnxruntime

shrunk_session = onnxruntime.InferenceSession(str(shrunk_path))
shrunk_answers = []
for start in range(0, len(test_texts), 64):
    tokens = tokenizer(test_texts[start:start + 64], padding=True, truncation=True,
                       max_length=max_tokens, return_tensors="np")
    logits = shrunk_session.run(["logits"], {"input_ids": tokens["input_ids"],
                                             "attention_mask": tokens["attention_mask"]})[0]
    shrunk_answers += [queue_names[queue_id] for queue_id in logits.argmax(axis=-1)]

shrunk_accuracy = accuracy(shrunk_answers, test_queues)
print(f"Naïve Bayes              {naive_bayes_accuracy:.1%}")
print(f"Fine-tuned DistilBERT    {fine_tuned_accuracy:.1%}")
print(f"  as 8-bit ONNX          {shrunk_accuracy:.1%}")
""")

md("""
## 6. The files the web app loads

`model/` now holds what the browser needs: `config.json` (with the 7 queue names), the tokenizer files, and
`onnx/model_quantized.onnx`. Upload this folder to the Hugging Face Hub, or copy it to `public/models/` for local testing.
The 32-bit `onnx/model.onnx` is deleted so it does not get uploaded by mistake.
""")

code("""
full_size_path.unlink()
for path in sorted(model_folder.rglob("*")):
    if path.is_file():
        print(f"{os.path.getsize(path) / 1e6:7.1f} MB  {path.relative_to(model_folder)}")
""")

notebook = nbf.v4.new_notebook()
notebook["cells"] = cells
notebook["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(notebook, Path(__file__).parent / "train.ipynb")
print("wrote training/train.ipynb")
