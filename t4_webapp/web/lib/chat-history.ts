"use client";

/**
 * Agent CX conversations kept in this browser (localStorage), so a sales advisor finds them again after a reload.
 * Nothing leaves the browser; at most MAX conversations are kept, the oldest are dropped first.
 */
const KEY = "cx-agent-conversations-v1";
const CURRENT = "cx-agent-current-v1";
const MAX = 30;

// assistant-ui's exported thread: messages with their parent ids; dates become strings in JSON
export type Repo = { headId?: string | null; messages: { message: Record<string, unknown>; parentId: string | null }[] };
export type Conversation = { id: string; title: string; updatedAt: number; repo: Repo };

const canStore = () => typeof window !== "undefined" && !!window.localStorage;

export function listConversations(): Conversation[] {
  if (!canStore()) return [];
  try {
    const rows = JSON.parse(localStorage.getItem(KEY) ?? "[]") as Conversation[];
    return Array.isArray(rows) ? rows.sort((a, b) => b.updatedAt - a.updatedAt) : [];
  } catch {
    return [];
  }
}

function write(rows: Conversation[]) {
  try {
    localStorage.setItem(KEY, JSON.stringify(rows.slice(0, MAX)));
  } catch {
    // storage full or blocked: drop the oldest half and try once more, never break the chat
    try {
      localStorage.setItem(KEY, JSON.stringify(rows.slice(0, Math.floor(MAX / 2))));
    } catch {
      /* ignore */
    }
  }
  window.dispatchEvent(new Event(KEY));
}

/** First question of the conversation, shortened: what the advisor will recognise in the list. */
export function titleOf(repo: Repo): string {
  for (const { message } of repo.messages) {
    if (message.role !== "user") continue;
    const parts = (message.content as { type: string; text?: string }[]) ?? [];
    const text = parts.map((p) => (p.type === "text" ? (p.text ?? "") : "")).join(" ").trim();
    if (text) return text.length > 70 ? `${text.slice(0, 67)}…` : text;
  }
  return "Nouvelle conversation";
}

export function saveConversation(id: string, repo: Repo) {
  if (!canStore() || !repo.messages.length) return;
  const rows = listConversations().filter((c) => c.id !== id);
  write([{ id, title: titleOf(repo), updatedAt: Date.now(), repo }, ...rows]);
}

export function deleteConversation(id: string) {
  if (!canStore()) return;
  write(listConversations().filter((c) => c.id !== id));
}

export function getConversation(id: string): Conversation | undefined {
  return listConversations().find((c) => c.id === id);
}

/** JSON turned the message dates into strings; the chat needs Date objects back. */
export function revive(repo: Repo): Repo {
  return {
    ...repo,
    messages: repo.messages.map((m) => ({
      ...m,
      message: { ...m.message, createdAt: new Date((m.message.createdAt as string | undefined) ?? Date.now()) },
    })),
  };
}

export const newConversationId = () => `conv-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`;

export function getCurrentId(): string | null {
  return canStore() ? localStorage.getItem(CURRENT) : null;
}

export function setCurrentId(id: string) {
  if (canStore()) localStorage.setItem(CURRENT, id);
}

export const HISTORY_EVENT = KEY;

/** "à l'instant", "il y a 5 min", "hier", or a date: short, in French. */
export function when(ts: number): string {
  const min = Math.round((Date.now() - ts) / 60000);
  if (min < 1) return "à l'instant";
  if (min < 60) return `il y a ${min} min`;
  const h = Math.round(min / 60);
  if (h < 24) return `il y a ${h} h`;
  if (h < 48) return "hier";
  return new Date(ts).toLocaleDateString("fr-FR", { day: "numeric", month: "short" });
}
