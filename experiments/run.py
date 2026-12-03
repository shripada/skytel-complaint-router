import csv, random, re, sys, time
import numpy as np, torch
from transformers import (AutoConfig, AutoModel, AutoModelForMaskedLM,
                          AutoModelForSequenceClassification, AutoTokenizer)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
D = "data/"
Q = ["network","mobile_data","recharge_plan","billing","sim_porting","broadband","customer_care"]
def rd(n):
    r = list(csv.DictReader(open(D+n, encoding="utf-8")))
    return [x["text"] for x in r], [Q.index(x["queue"]) for x in r]
trX, trY = rd("train.csv"); teX, teY = rd("test.csv")
B = "distilbert-base-uncased"
dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(B)
enc = lambda t: tok(t, padding=True, truncation=True, max_length=64, return_tensors="pt").to(dev)

print("== fill-mask", flush=True)
mlm = AutoModelForMaskedLM.from_pretrained(B).to(dev).eval()
for s in ["I have no [MASK] on my phone.", "My phone has no [MASK] at home.",
          "The internet is very [MASK] today.", "I want my money [MASK].",
          "Please send a [MASK] to fix my internet connection.",
          "I was charged twice on my [MASK] this month.",
          "I sat on the [MASK] of the river.", "I deposited money at the [MASK].",
          "The [MASK] is not working.", "The [MASK] is not working, I cannot make calls.",
          "ghar pe [MASK] nahi hai."]:
    e = enc([s]); pos = (e["input_ids"][0] == tok.mask_token_id).nonzero()[0, 0]
    with torch.no_grad(): p = mlm(**e).logits[0, pos].softmax(-1)
    v, i = p.topk(5)
    print(s, "->", [(tok.decode([int(a)]), round(float(b)*100, 1)) for a, b in zip(i, v)], flush=True)
del mlm

print("== frozen body + logistic regression on [CLS]", flush=True)
def cls(body, X):
    out = []
    with torch.no_grad():
        for s in range(0, len(X), 64): out.append(body(**enc(X[s:s+64])).last_hidden_state[:, 0].cpu())
    return torch.cat(out).numpy()
for name in ["pretrained", "random"]:
    torch.manual_seed(0)
    body = (AutoModel.from_pretrained(B) if name == "pretrained" else AutoModel.from_config(AutoConfig.from_pretrained(B))).to(dev).eval()
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.01)).fit(cls(body, trX), trY)
    print(name, round(clf.score(cls(body, teX), teY)*100, 1), flush=True)

def train(scratch, seed, passes):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if scratch:
        m = AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(B, num_labels=7))
    else:
        m = AutoModelForSequenceClassification.from_pretrained(B, num_labels=7)
    m.to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-5)
    pairs = list(zip(trX, trY)); t = time.time(); losses = []
    for _ in range(passes):
        m.train(); random.shuffle(pairs); tot = 0
        for s in range(0, len(pairs), 16):
            b = pairs[s:s+16]
            loss = m(**enc([x for x, _ in b]), labels=torch.tensor([y for _, y in b]).to(dev)).loss
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()*len(b)
        losses.append(round(tot/len(pairs), 3))
    m.eval(); ans = []
    with torch.no_grad():
        for s in range(0, len(teX), 64): ans += m(**enc(teX[s:s+64])).logits.argmax(-1).tolist()
    print("scratch" if scratch else "pretrained", "seed", seed, "passes", passes, "acc",
          round(100*np.mean(np.array(ans) == np.array(teY)), 1), losses, f"{time.time()-t:.0f}s", flush=True)
print("== training", dev, flush=True)
for seed in (0, 1, 2):
    train(False, seed, 4); train(True, seed, 4)
train(True, 0, 20)
m = AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(B, num_labels=7))
n = lambda ps: sum(p.numel() for p in ps)
print("params body", n(m.distilbert.parameters()), "head", n(m.pre_classifier.parameters())+n(m.classifier.parameters()))
