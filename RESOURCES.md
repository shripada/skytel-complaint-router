# BERT Fine-tuning Resources

## Knowledge

- [Course: Hugging Face LLM Course, Chapter 3 "Fine-tuning a pretrained model"](https://huggingface.co/learn/llm-course/chapter3/1)
  The canonical walk-through of exactly this recipe (AutoModelForSequenceClassification, tokeniser, training loop).
  Use for: the training loop, padding, and as the primary reading for most lessons.
- [Course: Hugging Face LLM Course, Chapter 3.4 "A full training"](https://huggingface.co/learn/llm-course/chapter3/4)
  A plain PyTorch loop, the same style as `training/make_notebook.py`. Use for: optimizer, loss.backward(), batches.
- [Course: Hugging Face LLM Course §2.4 "Tokenizers" and §2.5 "Handling multiple sequences"](https://huggingface.co/learn/llm-course/chapter2/4)
  Input ids, padding, attention masks, truncation; §2.5 shows why the mask is needed. Use for: the tokenisation lesson.
- [Course: Hugging Face LLM Course §6.6 "WordPiece tokenization"](https://huggingface.co/learn/llm-course/chapter6/6)
  How BERT's vocabulary is built and how words are split (longest match first). Use for: "why did X split like that?"
- [Paper: Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding" (2018)](https://arxiv.org/abs/1810.04805)
  Primary source for BERT, masked language modelling and the pretrain-then-fine-tune idea. Use for: what pretraining is.
- [Paper: Sanh et al., "DistilBERT, a distilled version of BERT" (2019)](https://arxiv.org/abs/1910.01108)
  Primary source for the model this repo uses: 40% smaller, 60% faster, keeps 97% of BERT's performance, same
  Wikipedia + BookCorpus pretraining data. Use for: why DistilBERT and not BERT.
- [Article: Jay Alammar, "The Illustrated BERT, ELMo, and co."](https://jalammar.github.io/illustrated-bert/)
  Visual explanation of pretraining vs fine-tuning and the [CLS] token. Use for: intuition and diagrams for students.
- [Docs: ONNX Runtime, "Quantize ONNX models"](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
  Official reference for `quantize_dynamic`; recommends dynamic quantisation for transformer models. Use for: lesson on shrinking.
- [Docs: Transformers.js pipelines](https://huggingface.co/docs/transformers.js/en/pipelines)
  Official docs for `pipeline("text-classification", …)` in the browser. Use for: lesson on serving.
- [Docs: scikit-learn, "Cross-validation: evaluating estimator performance"](https://scikit-learn.org/stable/modules/cross_validation.html)
  How test-set knowledge leaks into a model, and what validation sets and cross-validation do about it. Use for: evaluation.
- [Paper: Guo et al., "On Calibration of Modern Neural Networks" (2017)](https://arxiv.org/abs/1706.04599)
  Why a softmax score is not a trustworthy probability, and temperature scaling as a fix. Use for: confidence thresholds.

## Wisdom (Communities)

- [Hugging Face Forums, "Beginners" and "Course" categories](https://discuss.huggingface.co/)
  Maintained by Hugging Face staff; Chapter 3 has its own question threads. Use for: student questions that go
  beyond this repo, such as fine-tuning on their own data.

## Gaps
- No high-trust, student-level source yet on fine-tuning for code-mixed text (Hinglish). Worth finding before lesson 2.
