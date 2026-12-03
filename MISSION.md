# Mission: BERT fine-tuning, taught through the SkyTel Complaint Router

## Why
Students working through Lab W08-B should come away able to explain, in plain language, how a pretrained BERT
model is fine-tuned into a working business tool. Here that tool sends telecom complaints to 7 team queues and runs
in the browser. The codebase is the running example for every concept.

## Success looks like
- A student can trace one complaint through the whole system (raw text → tokens → logits → queue) and name the file
  and concept at each step.
- A student can explain why fine-tuning a pretrained model beats training from scratch, and why it beats Naïve Bayes
  here (93.4% vs 89.1%).
- A student can explain each training knob in the notebook (learning rate, batch size, passes, max tokens) and what
  changing it would do.
- A student can explain why the model is exported to ONNX and quantised to 8 bits, and what that costs (93.4% → 93.1%).
- A student can explain why running in the browser matters for privacy, cost and speed.

## Constraints
- Learners are students who are already comfortable with Python and classic ML (train/test split, Naïve Bayes,
  accuracy). Transformers are new to them.
- The goal is explanation, not re-engineering: lessons favour "why" and tracing over writing new code.
- Lessons must work as handouts: short, printable, self-contained HTML.

## Out of scope
- The maths of attention, beyond an intuitive picture.
- Training BERT from scratch (pretraining).
- The React UI internals, beyond the model worker.
- Large language model APIs, unless brought in as a comparison point later.
