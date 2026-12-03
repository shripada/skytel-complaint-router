import csv, numpy as np, torch
from transformers import AutoConfig, AutoModel, AutoTokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
D="data/"; B="distilbert-base-uncased"
def rd(n):
    r=list(csv.DictReader(open(D+n,encoding="utf-8"))); return [x["text"] for x in r],np.array([x["queue"] for x in r])
trX,trY=rd("train.csv"); teX,teY=rd("test.csv"); tok=AutoTokenizer.from_pretrained(B)
dev="mps" if torch.backends.mps.is_available() else "cpu"
def cls(b,X):
    o=[]
    with torch.no_grad():
        for s in range(0,len(X),64): o.append(b(**tok(X[s:s+64],padding=True,truncation=True,max_length=64,return_tensors="pt").to(dev)).last_hidden_state[:,0].cpu())
    return torch.cat(o).numpy()
preds={}
for name in ["pretrained","random0","random1","random2"]:
    if name=="pretrained": b=AutoModel.from_pretrained(B)
    else: torch.manual_seed(int(name[-1])); b=AutoModel.from_config(AutoConfig.from_pretrained(B))
    b=b.to(dev).eval(); A,T=cls(b,trX),cls(b,teX)
    g=GridSearchCV(make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000)),{"logisticregression__C":[.001,.01,.1,1]},cv=5).fit(A,trY)
    f=make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=.01)).fit(A,trY)
    preds[name]=f.predict(T)
    print(name,"feature mean/std",A.mean().round(4),A.std().round(4),"| C=.01 test",round(100*f.score(T,teY),1),"| CV-chosen",g.best_params_,"cv",round(100*g.best_score_,1),"test",round(100*g.score(T,teY),1),flush=True)
print("pretrained vs random0 same predictions:",(preds["pretrained"]==preds["random0"]).mean())
