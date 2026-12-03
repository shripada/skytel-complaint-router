# SkyTel Complaint Router

Sends each customer complaint for a made-up telecom operator, SkyTel, to one of 7 team queues. The model is a
DistilBERT fine-tuned on made-up complaints, shrunk to 67 MB, and run **inside the browser tab** with
transformers.js. There is no server: nothing a user types leaves their device.

| Model | Test accuracy (350 complaints) |
|---|---|
| Naïve Bayes (word and word-pair counts) | 89.1% |
| Fine-tuned DistilBERT | 93.4% |
| … as 8-bit ONNX, 67 MB (what the app runs) | 93.1% |

Queues: Network, Mobile data, Recharge & plan, Billing, SIM & porting, Broadband, Customer care.

## Folders

- `data/raw/<queue>.txt`: complaints written by an LLM, one per line (about 10% Hinglish). `python data/split.py`
  writes `train.csv` (1,178) and `test.csv` (50 per queue).
- `training/train.ipynb`: the Lab W08-B recipe with this data. Naïve Bayes baseline, fine-tune
  `distilbert-base-uncased`, export to ONNX, quantise to int8, check accuracy. It writes `model/`.
  Edit `training/make_notebook.py` and rerun it to change the notebook.
- `src/`: the React app. `model-worker.js` runs the model in a Web Worker so the page stays responsive.

## Run it

The 67 MB model file is not in this repo. Run `training/train.ipynb` once to create it in `model/`, then:

```bash
npm install
npm run link-model   # serves ./model at /models/skytel-complaint-router
npm run dev
```

## Deploy

1. Upload `model/` to the Hugging Face Hub as a public model repo.
2. On Vercel, set `VITE_MODEL_ID=<hf-user>/skytel-complaint-router` and deploy. Vercel detects Vite by itself.

Everything here (company, complaints, labels) is made up for teaching.
