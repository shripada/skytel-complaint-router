// Runs the fine-tuned DistilBERT in a background thread so the page never freezes.
import { env, pipeline } from "@huggingface/transformers";

// Set VITE_MODEL_ID (for example "your-name/skytel-complaint-router") to load from the Hugging Face Hub.
// Without it, the model is read from public/models/skytel-complaint-router (run `npm run link-model`).
const hubModelId = import.meta.env.VITE_MODEL_ID;
if (!hubModelId) {
  env.allowRemoteModels = false;
  env.allowLocalModels = true;
  env.localModelPath = "/models/";
}

let classifierPromise = null;

function loadClassifier() {
  classifierPromise ??= pipeline("text-classification", hubModelId || "skytel-complaint-router", {
    dtype: "q8",
    device: "wasm",
    progress_callback: (progress) => self.postMessage({ type: "progress", progress }),
  });
  return classifierPromise;
}

self.onmessage = async ({ data: request }) => {
  try {
    const classifier = await loadClassifier();
    if (request.type === "load") {
      self.postMessage({ type: "ready" });
      return;
    }
    const startTime = performance.now();
    const queueScoresPerComplaint = await classifier(request.complaints, { top_k: null });
    const seconds = (performance.now() - startTime) / 1000;
    self.postMessage({ type: "routed", requestId: request.requestId, queueScoresPerComplaint, seconds });
  } catch (error) {
    classifierPromise = null;
    self.postMessage({ type: "error", requestId: request.requestId, message: String(error?.message ?? error) });
  }
};
