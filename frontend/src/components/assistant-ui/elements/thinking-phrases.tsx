import { useEffect, useState } from "react";
import { ThinkingIndicator } from "./thinking-indicator";

// Matches the shimmer sweep and pause in ThinkingIndicator.
const PHRASE_INTERVAL_MS = 3000;

export const THINKING_PHRASES = [
  "Scaffolding", "Nudging", "Eliciting", "Finding the next step",
  "Following your reasoning", "Asking why", "Unpacking an assumption",
  "Making room to think", "Fading the scaffolds", "Tracing the misconception",
  "Connecting the steps", "Finding a useful hint", "Bridging ideas",
  "Building intuition", "Finding the pattern", "Turning the problem around",
  "Testing an intuition", "Following a thread", "Looking for the principle",
  "Exploring another angle", "Connecting the dots", "Carrying an idea forward",
  "Pondering", "Wondering", "Exploring", "Musing", "Reflecting", "Considering",
  "Imagining", "Contemplating", "Connecting ideas", "Building understanding",
  "Finding a thread", "Tracing ideas", "Unpacking the problem", "Making connections",
  "Turning the page", "Piecing it together", "Noodling", "Untangling", "Sketching ideas",
  "Shaping ideas", "Weaving thoughts", "Mulling it over", "Following a thought",
  "Catching the 510", "Reminiscing the College/Spadina 7-Eleven",
  "Counting the r’s in strawberry", "Forwardpropagating", "Thinking step by step",
  "Waiting for the aha moment",
] as const;

function nextHistory(previous: number[], count: number): number[] {
  const eligible = Array.from({ length: count }, (_, index) => index).filter((index) => !previous.includes(index));
  const next = eligible[Math.floor(Math.random() * eligible.length)];
  return [...previous, next].slice(-3);
}

export function RotatingThinkingIndicator({ elapsed }: { elapsed?: string }) {
  const [history, setHistory] = useState(() => [Math.floor(Math.random() * THINKING_PHRASES.length)]);

  useEffect(() => {
    const timer = window.setInterval(() => setHistory((previous) => nextHistory(previous, THINKING_PHRASES.length)), PHRASE_INTERVAL_MS);
    return () => window.clearInterval(timer);
  }, []);

  return <>
    <span className="sr-only">Thinking</span>
    <ThinkingIndicator aria-hidden="true" label={THINKING_PHRASES[history[history.length - 1]]} elapsed={elapsed} />
  </>;
}

const MODAL_PHRASES: Record<string, readonly string[]> = {
  "Waiting for a GPU": ["Waiting for a GPU", "Looking for available compute", "Waiting for a little computing power", "Saving a place in the GPU queue"],
  "Starting GPU": ["Starting GPU", "Getting compute ready", "Preparing the GPU", "Bringing the GPU online"],
  "Restoring snapshot": ["Restoring snapshot", "Picking up where we left off", "Bringing the snapshot back", "Unpacking a head start"],
  "Loading model": ["Loading model", "Getting the model into place", "Getting the model ready", "Making room for the model"],
  "Warming up model": ["Warming up model", "Getting the model ready", "Preparing for the first token", "Warming things up"],
  "Creating snapshot": ["Creating snapshot", "Saving the model's starting point", "Preparing a snapshot", "Capturing a head start"],
};

export function RotatingModalIndicator({ label, elapsed }: { label: string; elapsed?: string }) {
  const phrases = MODAL_PHRASES[label];
  const [history, setHistory] = useState([0]);

  useEffect(() => {
    if (!phrases) return;
    const timer = window.setInterval(() => setHistory((previous) => nextHistory(previous, phrases.length)), PHRASE_INTERVAL_MS);
    return () => window.clearInterval(timer);
  }, [phrases]);

  return <ThinkingIndicator icon="modal" label={phrases?.[history[history.length - 1]] ?? label} elapsed={elapsed} aria-live="off" />;
}
