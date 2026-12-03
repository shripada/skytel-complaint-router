import { useEffect, useState } from "react";
import sampleComplaints from "./sample-complaints.json";
import { CHECK_BELOW, QUEUE_IDS, QUEUES } from "./queues.js";
import { useComplaintRouter } from "./useRouter.js";

const QUICK_EXAMPLES = [
  "Recharged ₹299 two hours ago but the plan is still not active",
  "signal nahi hai ghar pe teen din se, call hi nahi lag raha",
  "Fibre router showing red light, technician didn't come on Monday",
];

const percent = (share) => `${Math.round(share * 100)}%`;
const megabytes = (bytes) => `${Math.round(bytes / 1e6)} MB`;

export default function App() {
  const { modelState, route } = useComplaintRouter();
  const [theme, setTheme] = useState(() =>
    window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light",
  );
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  const ready = modelState.status === "ready";

  return (
    <div className="page">
      <header className="top">
        <div className="brand">
          <span className="logo" aria-hidden="true">
            <svg viewBox="0 0 32 32">
              <path d="M8 11h16M8 16h11M8 21h7" />
            </svg>
          </span>
          <div>
            <h1>SkyTel Complaint Router</h1>
            <p className="subtitle">Sends each customer complaint to the team that can fix it.</p>
          </div>
        </div>
        <div className="top-right">
          <ModelBadge modelState={modelState} />
          <button
            className="ghost icon-button"
            onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
            aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
          >
            {theme === "dark" ? "☀" : "☾"}
          </button>
        </div>
      </header>

      {modelState.status === "error" && (
        <div className="error-box">The model could not load: {modelState.message}</div>
      )}

      <SingleComplaint ready={ready} route={route} />
      <Inbox ready={ready} route={route} />

      <footer>
        SkyTel is a made-up company and every complaint here is made up. The model is DistilBERT, fine-tuned on
        1,178 made-up complaints and shrunk to 67 MB. It routes 93.1% of 350 unseen test complaints correctly
        (Naïve Bayes: 89.1%). It runs inside this browser tab: nothing you type leaves your device.
      </footer>
    </div>
  );
}

function ModelBadge({ modelState }) {
  if (modelState.status === "ready") {
    return (
      <span className="badge ready">
        <span className="dot" /> Model ready · runs in your browser
      </span>
    );
  }
  if (modelState.status === "error") return <span className="badge failed">Model failed to load</span>;
  const { loadedBytes, totalBytes } = modelState;
  return (
    <span className="badge loading">
      <span className="dot" />
      {totalBytes ? `Loading model ${megabytes(loadedBytes)} of ${megabytes(totalBytes)}` : "Loading model…"}
    </span>
  );
}

function SingleComplaint({ ready, route }) {
  const [complaint, setComplaint] = useState(QUICK_EXAMPLES[0]);
  const [routing, setRouting] = useState(null);
  const [busy, setBusy] = useState(false);

  async function routeComplaint(text) {
    if (!text.trim()) return;
    setBusy(true);
    const { routings, seconds } = await route([text.trim()]);
    setRouting({ ...routings[0], milliseconds: seconds * 1000 });
    setBusy(false);
  }

  useEffect(() => {
    if (ready && !routing) routeComplaint(complaint);
  }, [ready]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <section className="card">
      <h2>One complaint</h2>
      <p className="hint">Type a complaint in English or Hinglish, the way a customer would write it.</p>
      <div className="single-grid">
        <div>
          <textarea
            rows={4}
            value={complaint}
            onChange={(event) => setComplaint(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) routeComplaint(complaint);
            }}
          />
          <div className="row">
            <button disabled={!ready || busy} onClick={() => routeComplaint(complaint)}>
              {busy ? "Routing…" : "Route it"}
            </button>
            <span className="examples">
              Try:
              {QUICK_EXAMPLES.map((example) => (
                <button
                  key={example}
                  className="chip"
                  disabled={!ready}
                  onClick={() => {
                    setComplaint(example);
                    routeComplaint(example);
                  }}
                >
                  {example.length > 34 ? `${example.slice(0, 32)}…` : example}
                </button>
              ))}
            </span>
          </div>
        </div>
        <div className="answer">
          {routing ? (
            <>
              <div className="verdict" style={{ "--queue": QUEUES[routing.bestQueue].colour }}>
                <span className="verdict-label">Send to</span>
                <span className="verdict-queue">{QUEUES[routing.bestQueue].name}</span>
                <span className="verdict-meta">
                  {percent(routing.confidence)} sure · {routing.milliseconds.toFixed(0)} ms
                  {routing.confidence < CHECK_BELOW && <span className="check">needs a person to check</span>}
                </span>
              </div>
              <ul className="bars">
                {routing.queueScores.map(({ label, score }) => (
                  <li key={label}>
                    <span className="bar-name">{QUEUES[label].name}</span>
                    <span className="bar-track">
                      <span
                        className="bar-fill"
                        style={{ width: percent(score), background: QUEUES[label].colour }}
                      />
                    </span>
                    <span className="bar-value">{percent(score)}</span>
                  </li>
                ))}
              </ul>
            </>
          ) : (
            <p className="hint">{ready ? "…" : "Waiting for the model to load."}</p>
          )}
        </div>
      </div>
    </section>
  );
}

function Inbox({ ready, route }) {
  const [inboxText, setInboxText] = useState("");
  const [madeUpLabels, setMadeUpLabels] = useState(null);
  const [sorted, setSorted] = useState(null);
  const [busy, setBusy] = useState(false);

  function loadSamples() {
    setInboxText(sampleComplaints.map((sample) => sample.text).join("\n"));
    setMadeUpLabels(new Map(sampleComplaints.map((sample) => [sample.text, sample.queue])));
    setSorted(null);
  }

  async function sortInbox() {
    const complaints = inboxText
      .split("\n")
      .map((line) => line.trim())
      .filter(Boolean);
    if (!complaints.length) return;
    setBusy(true);
    setSorted(await route(complaints));
    setBusy(false);
  }

  const routings = sorted?.routings ?? [];
  const labelled = madeUpLabels ? routings.filter((routing) => madeUpLabels.has(routing.complaint)) : [];
  const rightCount = labelled.filter((routing) => madeUpLabels.get(routing.complaint) === routing.bestQueue).length;
  const checkCount = routings.filter((routing) => routing.confidence < CHECK_BELOW).length;

  return (
    <section className="card">
      <h2>A whole inbox</h2>
      <p className="hint">One complaint per line. The model sorts all of them into the 7 team queues at once.</p>
      <textarea
        rows={6}
        value={inboxText}
        placeholder={"No signal in Baner since yesterday\nCharged ₹49 for a caller tune I never asked for\n…"}
        onChange={(event) => {
          setInboxText(event.target.value);
          setSorted(null);
        }}
      />
      <div className="row">
        <button disabled={!ready || busy || !inboxText.trim()} onClick={sortInbox}>
          {busy ? "Sorting…" : "Sort the inbox"}
        </button>
        <button className="ghost" onClick={loadSamples}>
          Load {sampleComplaints.length} sample complaints
        </button>
        {inboxText && (
          <button
            className="ghost"
            onClick={() => {
              setInboxText("");
              setMadeUpLabels(null);
              setSorted(null);
            }}
          >
            Clear
          </button>
        )}
      </div>

      {sorted && (
        <>
          <div className="stats">
            <Stat value={routings.length} label="complaints sorted" />
            <Stat value={`${sorted.seconds.toFixed(1)} s`} label="on this device" />
            <Stat
              value={`${((sorted.seconds * 1000) / routings.length).toFixed(0)} ms`}
              label="per complaint"
            />
            {labelled.length > 0 && (
              <Stat value={`${rightCount} of ${labelled.length}`} label="match the made-up answer" />
            )}
            <Stat value={checkCount} label={`below ${percent(CHECK_BELOW)} sure`} />
          </div>
          <div className="board">
            {QUEUE_IDS.map((queueId) => {
              const inQueue = routings
                .filter((routing) => routing.bestQueue === queueId)
                .sort((first, second) => first.confidence - second.confidence);
              return (
                <div className="column" key={queueId} style={{ "--queue": QUEUES[queueId].colour }}>
                  <div className="column-head">
                    <span className="column-name">{QUEUES[queueId].name}</span>
                    <span className="column-count">{inQueue.length}</span>
                  </div>
                  <div className="column-detail">{QUEUES[queueId].detail}</div>
                  {inQueue.map((routing, index) => {
                    const madeUp = madeUpLabels?.get(routing.complaint);
                    const wrong = madeUp && madeUp !== routing.bestQueue;
                    return (
                      <div className={`ticket${wrong ? " wrong" : ""}`} key={index}>
                        <p>{routing.complaint}</p>
                        <div className="ticket-meta">
                          <span className={routing.confidence < CHECK_BELOW ? "check" : ""}>
                            {percent(routing.confidence)}
                          </span>
                          {wrong && <span className="should-be">made-up answer: {QUEUES[madeUp].name}</span>}
                        </div>
                      </div>
                    );
                  })}
                </div>
              );
            })}
          </div>
        </>
      )}
    </section>
  );
}

function Stat({ value, label }) {
  return (
    <div className="stat">
      <span className="stat-value">{value}</span>
      <span className="stat-label">{label}</span>
    </div>
  );
}
