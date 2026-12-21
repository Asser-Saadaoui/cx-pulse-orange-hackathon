"use client";

/** Open the Agent CX panel from anywhere, optionally with a question already typed (not sent). */
export const AGENT_EVENT = "cx:agent";

export function openAgent(prompt?: string) {
  window.dispatchEvent(new CustomEvent(AGENT_EVENT, { detail: { prompt } }));
}
