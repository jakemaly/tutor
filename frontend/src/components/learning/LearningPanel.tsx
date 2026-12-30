import { useCallback, useEffect, useState } from "react";
import { ensureGuest } from "@/lib/saved-threads";

type Evidence = { id: string; item_id: string; answer: string; correct: boolean | null; assisted: boolean; first_unaided: boolean; skipped: boolean };
type Item = { id: string; prompt: string };
type Snapshot = { history: Evidence[]; recommendation: { item: Item; reason: string } | null; choices: { item: Item }[] };
const exerciseNames: Record<string, string> = {
  "linear-1": "Solve for x: 2x + 3 = 11",
  "linear-2": "Solve for x: 3x - 5 = 16",
  "linear-3": "Solve for x: 5x + 2 = 17",
  "linear-1-variant": "Solve for x: 2x + 5 = 17",
  "linear-2-variant": "Solve for x: 3x - 4 = 14",
  "linear-3-variant": "Solve for x: 5x + 3 = 28",
};

type Submission = { id: string; item_id: string; answer: string; skip: boolean };

async function request(path: string, method = "GET", body?: object) {
  await ensureGuest();
  const response = await fetch(`/api/learning${path}`, {
    method, cache: "no-store", ...(body ? { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {}),
  });
  if (!response.ok) throw new Error("Could not access learning practice. Please try again.");
  return response;
}

function newId() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

export default function LearningPanel() {
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const [selected, setSelected] = useState<Item | null>(null);
  const [attempt, setAttempt] = useState(newId);
  const [answer, setAnswer] = useState("");
  const [hint, setHint] = useState("");
  const [result, setResult] = useState<Evidence | null>(null);
  const [pending, setPending] = useState<Submission | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const load = useCallback(async () => setSnapshot(await (await request("")).json()), []);
  useEffect(() => { void load().catch(() => setError("Could not load learning practice. Please try again.")); }, [load]);

  async function action(fn: () => Promise<void>) {
    setBusy(true);
    setError("");
    try { await fn(); } catch { setError("Could not update learning practice. Please try again."); } finally { setBusy(false); }
  }
  const item = selected ?? snapshot?.recommendation?.item;
  async function send(payload: Submission) {
    setPending(payload);
    await action(async () => {
      const response = await request("/attempts", "POST", payload);
      const saved: Evidence = await response.json();
      setResult(saved);
      setSnapshot((current) => current ? { ...current, history: [...current.history.filter((row) => row.id !== saved.id), saved] } : current);
      setPending(null);
    });
  }
  async function next() {
    await action(async () => { await load(); setSelected(null); setAttempt(newId()); setAnswer(""); setHint(""); setResult(null); });
  }
  return <section aria-label="My learning" className="learning-panel">
    <div className="learning-content">
      <header className="learning-header">
        <span className="learning-eyebrow">Your practice space</span>
        <h2>My learning</h2>
        <p>Build confidence with linear equations, one step at a time.</p>
      </header>
      {error && <div className="learning-error" role="alert">{error} {pending ? <button type="button" disabled={busy} onClick={() => void send(pending)}>Retry submission</button> : <button type="button" disabled={busy} onClick={() => void action(load)}>Retry loading</button>}</div>}
      {!snapshot && !error && <p role="status">Loading practice…</p>}
      {snapshot && <>
        <div className="learning-card">
          <span className="learning-eyebrow">Practice</span>
          {!item && <><h3>You've completed the practice set.</h3>{snapshot.choices.length > 0 && <><p>Choose an optional equation for more practice:</p><div className="learning-choices">{snapshot.choices.map((choice) => <button key={choice.item.id} type="button" disabled={busy} onClick={() => setSelected(choice.item)}>{choice.item.prompt}</button>)}</div></>}</>}
          {item && <>
            {!selected && snapshot.recommendation && <p>{snapshot.recommendation.reason}</p>}
            <h3 className="learning-question">{item.prompt}</h3>
            {!result ? <>
              <form onSubmit={(event) => { event.preventDefault(); if (!busy && !pending && answer.trim()) void send({ id: attempt, item_id: item.id, answer, skip: false }); }}>
                <label htmlFor="learning-answer">Answer</label>
                <div className="learning-answer-row"><input id="learning-answer" value={answer} onChange={(event) => setAnswer(event.target.value)} disabled={busy || !!pending} autoComplete="off" placeholder="Enter your answer" /><button className="learning-primary" type="submit" disabled={busy || !!pending || !answer.trim()}>Submit</button></div>
              </form>
              <div className="learning-actions"><button type="button" disabled={busy || !!pending} onClick={() => void action(async () => { const response = await request("/help", "POST", { id: attempt, item_id: item.id }); setHint((await response.json()).hint); })}>Help</button><button type="button" disabled={busy || !!pending} onClick={() => void send({ id: attempt, item_id: item.id, answer: "", skip: true })}>Skip</button></div>
              {hint && <div className="learning-hint" role="status"><strong>Hint</strong><p>{hint}</p></div>}
            </> : <><p className="learning-result" role="status">{result.skipped ? "Skipped" : result.correct ? "Correct" : "Not correct"}{result.assisted ? " · Help used" : result.first_unaided ? " · First unaided attempt" : ""}</p><button className="learning-primary" type="button" disabled={busy} onClick={() => void next()}>Next practice</button></>}
          </>}
        </div>
        <details className="learning-details">
          <summary>Practice progress</summary>
          <p>Counts from your recent saved attempts; categories can overlap. These records describe practice, not mastery.</p>
          {([
            ["First unaided", snapshot.history.filter((entry) => entry.first_unaided).length],
            ["Help used", snapshot.history.filter((entry) => entry.assisted).length],
            ["Skipped", snapshot.history.filter((entry) => entry.skipped).length],
          ] as const).map(([label, count]) => <div className="learning-progress" key={label}><label>{label}: {count} <progress value={count} max={Math.max(snapshot.history.length, 1)} /></label></div>)}
        </details>
        <details className="learning-details">
          <summary>Practice history</summary>
          {snapshot.history.length === 0 ? <p>No saved attempts yet.</p> : <ul className="learning-history">{snapshot.history.map((entry) => <li key={entry.id}><span>{exerciseNames[entry.item_id] ?? "Practice exercise"}</span><span>{entry.skipped ? "Skipped" : entry.correct ? "Correct" : "Not correct"}{entry.assisted ? " · Help used" : entry.first_unaided ? " · First unaided" : ""}</span></li>)}</ul>}
          {!confirmDelete ? <button className="learning-delete" type="button" disabled={busy || !!pending} onClick={() => setConfirmDelete(true)}>Delete practice history</button> : <div className="learning-confirm"><p>Delete all practice history?</p><p>This cannot be undone.</p><div className="learning-actions"><button type="button" disabled={busy} onClick={() => setConfirmDelete(false)}>Cancel</button><button className="learning-delete" type="button" disabled={busy || !!pending} onClick={() => void action(async () => { await request("", "DELETE"); await load(); setSelected(null); setAttempt(newId()); setAnswer(""); setHint(""); setResult(null); setConfirmDelete(false); })}>Confirm delete</button></div></div>}
        </details>
      </>}
    </div>
  </section>;
}
