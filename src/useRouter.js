import { useCallback, useEffect, useRef, useState } from "react";

// Talks to the model worker. Returns the model's loading state and a route(complaints) function.
export function useComplaintRouter() {
  const workerRef = useRef(null);
  const pendingRef = useRef(new Map());
  const nextRequestId = useRef(1);
  const [modelState, setModelState] = useState({ status: "loading", loadedBytes: 0, totalBytes: 0 });

  useEffect(() => {
    const worker = new Worker(new URL("./model-worker.js", import.meta.url), { type: "module" });
    workerRef.current = worker;
    const fileProgress = new Map();

    worker.onmessage = ({ data: message }) => {
      if (message.type === "progress") {
        const { status, file, loaded, total } = message.progress;
        if (status === "progress" && total) {
          fileProgress.set(file, { loaded, total });
          let loadedBytes = 0;
          let totalBytes = 0;
          for (const part of fileProgress.values()) {
            loadedBytes += part.loaded;
            totalBytes += part.total;
          }
          setModelState({ status: "loading", loadedBytes, totalBytes });
        }
      } else if (message.type === "ready") {
        setModelState((state) => ({ ...state, status: "ready" }));
      } else if (message.type === "routed" || message.type === "error") {
        const pending = pendingRef.current.get(message.requestId);
        if (message.type === "error" && !pending) {
          setModelState({ status: "error", message: message.message });
          return;
        }
        pendingRef.current.delete(message.requestId);
        if (message.type === "routed") pending.resolve(message);
        else pending.reject(new Error(message.message));
      }
    };
    worker.postMessage({ type: "load" });
    return () => worker.terminate();
  }, []);

  const route = useCallback((complaints) => {
    const requestId = nextRequestId.current++;
    return new Promise((resolve, reject) => {
      pendingRef.current.set(requestId, { resolve, reject });
      workerRef.current.postMessage({ type: "route", requestId, complaints });
    }).then(({ queueScoresPerComplaint, seconds }) => ({
      seconds,
      routings: queueScoresPerComplaint.map((queueScores, index) => ({
        complaint: complaints[index],
        queueScores,
        bestQueue: queueScores[0].label,
        confidence: queueScores[0].score,
      })),
    }));
  }, []);

  return { modelState, route };
}
