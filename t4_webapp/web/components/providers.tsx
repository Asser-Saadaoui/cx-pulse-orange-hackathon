"use client";

import {
  AssistantRuntimeProvider,
  useLocalRuntime,
  type ChatModelAdapter,
  type ThreadAssistantMessagePart,
} from "@assistant-ui/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Suspense, useState, type ReactNode } from "react";

import type { UiAction } from "@/components/agent/agent-parts";
import { Toaster } from "@/components/ui/sonner";
import { NavTracker } from "@/lib/nav-history";
import { TooltipProvider } from "@/components/ui/tooltip";

type AgentReply = { text: string; sources: string[]; actions: UiAction[]; mode: string };

/** What a sales advisor reads when the agent cannot answer: what happened and what to do, no codes. */
const AGENT_ERRORS = {
  network: "Impossible de joindre l'assistant. Vérifiez votre connexion, puis cliquez sur « Réessayer ».",
  busy: "L'assistant reçoit beaucoup de demandes. Patientez quelques secondes, puis cliquez sur « Réessayer ».",
  server: "L'assistant a rencontré un problème et n'a pas pu répondre. Cliquez sur « Réessayer » dans un instant.",
  generic: "La réponse n'a pas pu s'afficher. Cliquez sur « Réessayer » ou reformulez votre question.",
};

type StreamEvent =
  | { type: "step"; label: string }
  | { type: "text"; delta: string }
  | { type: "reset" }
  | ({ type: "done"; steps?: string[] } & AgentReply);

/**
 * assistant-ui → FastAPI /agent/stream (Bedrock Nova Lite). The answer is shown while it is written, with a live
 * line of what the agent checks; the final reply then adds the action cards and the sources.
 */
const cxAgentAdapter: ChatModelAdapter = {
  async *run({ messages, abortSignal }) {
    const history = messages
      .filter((m) => m.role === "user" || m.role === "assistant")
      .map((m) => ({
        role: m.role,
        content: m.content
          .map((p) => (p.type === "text" ? p.text : ""))
          .join("")
          .trim(),
      }))
      .filter((m) => m.content);
    let r: Response;
    try {
      r = await fetch("/api/agent/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: history }),
        signal: abortSignal,
      });
    } catch (e) {
      if (abortSignal.aborted) throw e; // the advisor pressed stop: no message
      console.error("Agent CX: network error", e);
      throw new Error(AGENT_ERRORS.network);
    }
    if (!r.ok || !r.body) {
      console.error("Agent CX: HTTP", r.status, await r.text().catch(() => ""));
      throw new Error(r.status === 429 ? AGENT_ERRORS.busy : r.status >= 500 ? AGENT_ERRORS.server : AGENT_ERRORS.generic);
    }

    const run = `run-${Date.now()}`;
    const steps: string[] = [];
    let text = "";
    let done: (StreamEvent & { type: "done" }) | null = null;
    const build = (): ThreadAssistantMessagePart[] => [
      ...(steps.length
        ? [
            {
              type: "tool-call",
              toolCallId: `${run}-steps`,
              toolName: "agent_steps",
              args: { steps: [...steps], running: !done },
              argsText: "",
              result: { ok: true },
            } as ThreadAssistantMessagePart,
          ]
        : []),
      // action cards first (on a narrow panel they matter more than the text), then the answer, then its sources
      ...(done?.actions ?? []).map(
        (a, i): ThreadAssistantMessagePart => ({
          type: "tool-call",
          toolCallId: `${run}-ui-${i}`,
          toolName: "ui_action",
          args: a,
          argsText: JSON.stringify(a),
          result: { proposed: true },
        }),
      ),
      ...(text ? [{ type: "text", text } as ThreadAssistantMessagePart] : []),
      ...(done
        ? [
            {
              type: "tool-call",
              toolCallId: `${run}-meta`,
              toolName: "reply_meta",
              args: { sources: done.sources, mode: done.mode },
              argsText: "",
              result: { ok: true },
            } as ThreadAssistantMessagePart,
          ]
        : []),
    ];

    const reader = r.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    try {
      while (!done) {
        const { value, done: eof } = await reader.read();
        if (eof) break;
        buf += decoder.decode(value, { stream: true });
        let nl: number;
        let changed = false;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line) continue;
          const ev = JSON.parse(line) as StreamEvent;
          if (ev.type === "step") steps.push(ev.label);
          else if (ev.type === "text") text += ev.delta;
          else if (ev.type === "reset") text = "";
          else if (ev.type === "done") {
            done = ev;
            text = ev.text; // the final text is the reference (thinking removed, complete)
          }
          changed = true;
        }
        if (changed) yield { content: build() };
      }
    } catch (e) {
      if (abortSignal.aborted) throw e;
      console.error("Agent CX: stream interrupted", e);
      throw new Error(AGENT_ERRORS.network);
    }
    if (!done) {
      console.error("Agent CX: stream ended without a final answer");
      throw new Error(AGENT_ERRORS.server);
    }
    yield { content: build() };
  },
};

function AgentRuntime({ children }: { children: ReactNode }) {
  const runtime = useLocalRuntime(cxAgentAdapter);
  return (
    <AssistantRuntimeProvider runtime={runtime}>
      {children}
    </AssistantRuntimeProvider>
  );
}

export function Providers({ children }: { children: ReactNode }) {
  const [qc] = useState(() => new QueryClient({ defaultOptions: { queries: { refetchOnWindowFocus: false } } }));
  return (
    <QueryClientProvider client={qc}>
      <TooltipProvider>
        <AgentRuntime>{children}</AgentRuntime>
        <Suspense>
          <NavTracker />
        </Suspense>
        <Toaster richColors position="top-center" />
      </TooltipProvider>
    </QueryClientProvider>
  );
}
