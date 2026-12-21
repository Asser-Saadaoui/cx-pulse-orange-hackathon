"use client";

import { ChevronDownIcon, HistoryIcon, PlusIcon } from "lucide-react";
import { AGENT_EVENT } from "@/lib/agent-bus";
import {
  deleteConversation,
  getConversation,
  getCurrentId,
  HISTORY_EVENT,
  listConversations,
  newConversationId,
  revive,
  saveConversation,
  setCurrentId,
  when,
  type Conversation,
  type Repo,
} from "@/lib/chat-history";
import { Trash2Icon } from "lucide-react";

import {
  type ComponentPropsWithoutRef,
  type FC,
  forwardRef,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  AssistantModalPrimitive,
  useAui,
  useAuiEvent,
  useAuiState,
} from "@assistant-ui/react";

import { Thread } from "@/components/assistant-ui/elements/thread.aui";
import { AgentActionCard, AgentWelcome, InlineToolGroup } from "@/components/agent/agent-parts";
import { TooltipIconButton } from "@/components/assistant-ui/elements/tooltip-icon-button";
import { type ModalView, useModalSize } from "../utils/modal-size";

export const AssistantModal: FC = () => {
  const [view, setView] = useState<ModalView>("thread");
  const contentRef = useRef<HTMLDivElement>(null);
  const titleId = useId();
  const { size, reset, handleProps } = useModalSize(contentRef);
  const thread = useMemo(
    () => <Thread components={{ ToolFallback: AgentActionCard, ToolGroup: InlineToolGroup, Welcome: AgentWelcome }} />,
    [],
  );

  useAuiEvent("thread.runStart", () => setView("thread"));

  // Conversations are kept in this browser: restore the last one, save after every answer.
  const aui = useAui();
  // which conversation is on screen: the last one used in this browser, or a fresh one
  const [convId, setConvId] = useState<string | null>(() =>
    typeof window === "undefined" ? null : (getConversation(getCurrentId() ?? "")?.id ?? newConversationId()),
  );
  useEffect(() => {
    if (!convId) return;
    setCurrentId(convId);
    const saved = getConversation(convId);
    if (!saved) return;
    try {
      aui.thread().import(revive(saved.repo) as never);
    } catch {
      /* an unreadable old conversation: start fresh */
    }
    // restore once, on mount only
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [aui]);
  const save = () => {
    if (convId) saveConversation(convId, aui.thread().export() as unknown as Repo);
  };
  useAuiEvent("thread.runEnd", save);

  const startNew = () => {
    save();
    const id = newConversationId();
    setCurrentId(id);
    setConvId(id);
    aui.thread().reset();
    setView("thread");
  };
  const openConversation = (c: Conversation) => {
    save();
    try {
      aui.thread().import(revive(c.repo) as never);
    } catch {
      aui.thread().reset();
    }
    setCurrentId(c.id);
    setConvId(c.id);
    setView("thread");
  };

  // Lets the sidebar link and the customer card open the popup, with a question typed in.
  const [open, setOpen] = useState(false);

  // Fit the card to its content while the conversation is empty (welcome + suggestions), never smaller than the
  // default 500 px and never taller than the screen; once a conversation starts it keeps that size and scrolls.
  const empty = useAuiState((s) => s.thread.messages.length === 0);
  const [fit, setFit] = useState<number | null>(null);
  useEffect(() => {
    if (!open || !empty || view !== "thread") return;
    let ro: ResizeObserver | null = null;
    const frame = requestAnimationFrame(() => {
      const card = contentRef.current;
      const vp = card?.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]');
      if (!card || !vp) return;
      const measure = () => {
        const need = Math.ceil(card.clientHeight - vp.clientHeight + vp.scrollHeight);
        setFit((prev) => (prev !== null && Math.abs(prev - need) < 2 ? prev : Math.max(500, need)));
      };
      measure();
      ro = new ResizeObserver(measure);
      for (const child of Array.from(vp.children)) ro.observe(child);
    });
    return () => {
      cancelAnimationFrame(frame);
      ro?.disconnect();
    };
  }, [open, empty, view]);
  useEffect(() => {
    const onOpen = (e: Event) => {
      const prompt = (e as CustomEvent<{ prompt?: string }>).detail?.prompt;
      setView("thread");
      setOpen(true);
      if (prompt) aui.thread().composer().setText(prompt);
    };
    window.addEventListener(AGENT_EVENT, onOpen);
    return () => window.removeEventListener(AGENT_EVENT, onOpen);
  }, [aui]);

  return (
    <AssistantModalPrimitive.Root
      open={open}
      onOpenChange={(o) => {
        setOpen(o);
        if (o) setView("thread");
      }}
    >
      <AssistantModalPrimitive.Anchor className="aui-root aui-modal-anchor fixed end-4 bottom-4 size-13">
        <AssistantModalPrimitive.Trigger asChild>
          <AssistantModalButton />
        </AssistantModalPrimitive.Trigger>
      </AssistantModalPrimitive.Anchor>
      <AssistantModalPrimitive.Content
        ref={contentRef}
        sideOffset={16}
        aria-labelledby={titleId}
        style={size ?? (fit ? { height: `min(${fit}px, var(--radix-popover-content-available-height))` } : undefined)}
        className="group/modal aui-root aui-modal-content bg-popover text-popover-foreground data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95 data-[state=open]:slide-in-from-bottom-2 data-[state=closed]:animate-out data-[state=closed]:fade-out-0 data-[state=closed]:zoom-out-95 data-[state=closed]:slide-out-to-bottom-2 [&[data-state=open]_.aui-thread-viewport-footer]:animate-in [&[data-state=open]_.aui-thread-viewport-footer]:fade-in-0 [&[data-state=open]_.aui-thread-viewport-footer]:slide-in-from-bottom-2 [&[data-state=open]_.aui-thread-viewport-footer]:fill-mode-backwards [&_.aui-thread-viewport-footer]:bg-popover ring-foreground/10 z-50 flex h-125 max-h-(--radix-popover-content-available-height) w-100 max-w-[calc(100vw-2rem)] origin-(--radix-popover-content-transform-origin) flex-col overflow-clip overscroll-contain rounded-xl p-0 antialiased shadow-[0_16px_48px_-24px_rgb(0_0_0/0.25)] ring-1 transition-none ease-[cubic-bezier(0.32,0.72,0,1)] outline-none data-[state=closed]:duration-200 data-[state=open]:duration-300 motion-reduce:animate-none dark:shadow-[0_16px_48px_-24px_rgb(0_0_0/0.6)] [&_.aui-thread-root]:bg-inherit motion-reduce:[&_.aui-thread-viewport-footer]:animate-none [&_[data-slot=aui\_thread-viewport]]:[scrollbar-gutter:stable_both-edges] [&[data-state=open]_.aui-thread-viewport-footer]:delay-100 [&[data-state=open]_.aui-thread-viewport-footer]:duration-300 [&[data-state=open]_.aui-thread-viewport-footer]:ease-[cubic-bezier(0.32,0.72,0,1)]"
      >
        <AssistantModalResizeHandle {...handleProps} onDoubleClick={reset} />
        <AssistantModalHeader
          titleId={titleId}
          view={view}
          onViewChange={setView}
          onNew={startNew}
          convId={convId}
        />
        <div className="aui-modal-body relative min-h-0 flex-1">
          <div
            ref={(node) => {
              if (node) node.inert = view === "list";
            }}
            className="aui-modal-thread h-full"
          >
            {thread}
          </div>
          {view === "list" && (
            <SavedConversations currentId={convId} onOpen={openConversation} onDeleteCurrent={startNew} />
          )}
        </div>
      </AssistantModalPrimitive.Content>
    </AssistantModalPrimitive.Root>
  );
};

const AssistantModalHeader: FC<{
  titleId: string;
  view: ModalView;
  onViewChange: (view: ModalView) => void;
  onNew: () => void;
  convId: string | null;
}> = ({ titleId, view, onViewChange, onNew, convId }) => {
  const saved = useSavedConversations();
  const title = saved.find((c) => c.id === convId)?.title;
  const hasThreads = saved.length > 0;
  const titleRef = useRef<HTMLHeadingElement>(null);
  const shownViewRef = useRef(view);

  useEffect(() => {
    if (shownViewRef.current === view) return;
    shownViewRef.current = view;
    const heading = titleRef.current;
    const active = document.activeElement;
    if (
      active === document.body ||
      active === heading?.closest("[role='dialog']")
    ) {
      heading?.focus();
    }
  }, [view]);

  return (
    <div className="aui-modal-header border-foreground/10 flex h-11 shrink-0 items-center gap-2 border-b ps-3.5 pe-2">
      <h2
        ref={titleRef}
        id={titleId}
        tabIndex={-1}
        className="aui-modal-title min-w-0 flex-1 truncate text-[13px] font-medium outline-none"
      >
        {view === "list" ? "Conversations précédentes" : title || "Agent CX"}
      </h2>
      <div className="flex shrink-0 items-center gap-0.5">
        <TooltipIconButton
          tooltip="Conversations précédentes"
          side="bottom"
          aria-pressed={view === "list"}
          disabled={!hasThreads && view === "thread"}
          className="aui-modal-threads text-muted-foreground hover:text-foreground aria-pressed:bg-muted aria-pressed:text-foreground size-7 rounded-md p-0"
          onClick={() => onViewChange(view === "list" ? "thread" : "list")}
        >
          <HistoryIcon className="size-3.5" />
        </TooltipIconButton>
        <TooltipIconButton
          tooltip="Nouvelle conversation"
          side="bottom"
          className="aui-modal-new text-muted-foreground hover:text-foreground size-7 rounded-md p-0"
          onClick={onNew}
        >
          <PlusIcon className="size-3.5" />
        </TooltipIconButton>
      </div>
    </div>
  );
};

function useSavedConversations() {
  const [rows, setRows] = useState<Conversation[]>([]);
  useEffect(() => {
    const load = () => setRows(listConversations());
    load();
    window.addEventListener(HISTORY_EVENT, load);
    window.addEventListener("storage", load);
    return () => {
      window.removeEventListener(HISTORY_EVENT, load);
      window.removeEventListener("storage", load);
    };
  }, []);
  return rows;
}

/** Conversations saved in this browser, newest first: open one, or delete it. */
const SavedConversations: FC<{
  currentId: string | null;
  onOpen: (c: Conversation) => void;
  onDeleteCurrent: () => void;
}> = ({ currentId, onOpen, onDeleteCurrent }) => {
  const rows = useSavedConversations();
  const [search, setSearch] = useState("");
  const q = search.trim().toLowerCase();
  const shown = q ? rows.filter((c) => c.title.toLowerCase().includes(q)) : rows;
  return (
    <div className="aui-modal-thread-list bg-popover absolute inset-0 flex flex-col gap-2 overflow-y-auto p-2">
      {rows.length > 0 && (
        <input
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Chercher une conversation…"
          aria-label="Chercher une conversation"
          className="border-input focus-visible:ring-ring/50 h-8 rounded-md border bg-transparent px-2.5 text-sm outline-none focus-visible:ring-2"
        />
      )}
      {shown.length === 0 && (
        <p className="text-muted-foreground px-2 py-6 text-center text-sm">
          {rows.length === 0 ? "Aucune conversation pour l'instant. Vos échanges avec l'agent seront gardés ici." : "Aucune conversation ne correspond."}
        </p>
      )}
      <ul className="flex flex-col gap-0.5">
        {shown.map((c) => (
          <li key={c.id} className="group/item flex items-center gap-1">
            <button
              type="button"
              onClick={() => onOpen(c)}
              aria-current={c.id === currentId ? "true" : undefined}
              className="hover:bg-muted aria-[current=true]:bg-muted flex min-w-0 flex-1 flex-col items-start rounded-md px-2.5 py-2 text-left"
            >
              <span className="w-full truncate text-sm">{c.title}</span>
              <span className="text-muted-foreground text-xs">{when(c.updatedAt)}</span>
            </button>
            <button
              type="button"
              aria-label={`Supprimer « ${c.title} »`}
              title="Supprimer"
              onClick={() => {
                deleteConversation(c.id);
                if (c.id === currentId) onDeleteCurrent();
              }}
              className="text-muted-foreground hover:text-destructive rounded-md p-2 opacity-60 group-hover/item:opacity-100"
            >
              <Trash2Icon className="size-3.5" />
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
};

const AssistantModalResizeHandle: FC<ComponentPropsWithoutRef<"button">> = (
  props,
) => {
  return (
    <button
      type="button"
      aria-label="Resize Assistant"
      className="aui-modal-resize-handle group-hover/modal:border-foreground/15 hover:border-foreground/40 focus-visible:border-ring absolute start-0 top-0 z-10 size-6 cursor-nwse-resize touch-none rounded-ss-xl border-s-2 border-t-2 border-transparent transition-colors outline-none [clip-path:polygon(0_0,100%_0,100%_6px,6px_6px,6px_100%,0_100%)] motion-reduce:transition-none rtl:cursor-nesw-resize rtl:[clip-path:polygon(0_0,100%_0,100%_100%,calc(100%_-_6px)_100%,calc(100%_-_6px)_6px,0_6px)]"
      {...props}
    />
  );
};

/**
 * Speech bubble (same drawing as lucide's message-square-text) whose three text lines write themselves in turn,
 * slowly, then fade and start again: the chat looks alive without blinking. Still for reduced motion (globals.css).
 */
function ChatGlyph(props: ComponentPropsWithoutRef<"svg">) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={2}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden
      {...props}
    >
      <path d="M22 17a2 2 0 0 1-2 2H6.828a2 2 0 0 0-1.414.586l-2.202 2.202A.71.71 0 0 1 2 21.286V5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2z" />
      <path className="cx-chat-line" pathLength={1} d="M7 7h8" />
      <path className="cx-chat-line" pathLength={1} d="M7 11h10" style={{ animationDelay: "0.45s" }} />
      <path className="cx-chat-line" pathLength={1} d="M7 15h6" style={{ animationDelay: "0.9s" }} />
    </svg>
  );
}

type AssistantModalButtonProps = { "data-state"?: "open" | "closed" };

const AssistantModalButton = forwardRef<
  HTMLButtonElement,
  AssistantModalButtonProps
>(({ "data-state": state, ...rest }, ref) => {
  const tooltip = state === "open" ? "Close Assistant" : "Open Assistant";

  return (
    <TooltipIconButton
      variant="ghost"
      tooltip={tooltip}
      side="left"
      {...rest}
      className="aui-modal-button bg-background text-foreground border-border/60 hover:border-border hover:bg-background size-full rounded-full border transition-[border-color,scale] duration-150 ease-out active:scale-96 motion-reduce:transition-none"
      ref={ref}
    >
      <ChatGlyph
        data-state={state}
        className="aui-modal-button-closed-icon absolute size-6 transition-[scale,opacity,filter] duration-200 ease-[cubic-bezier(0.2,0,0,1)] data-[state=closed]:scale-100 data-[state=closed]:opacity-100 data-[state=closed]:blur-[0px] data-[state=open]:scale-25 data-[state=open]:opacity-0 data-[state=open]:blur-[4px] motion-reduce:transition-none"
      />

      <ChevronDownIcon
        data-state={state}
        className="aui-modal-button-open-icon absolute size-6 transition-[scale,opacity,filter] duration-200 ease-[cubic-bezier(0.2,0,0,1)] data-[state=closed]:scale-25 data-[state=closed]:opacity-0 data-[state=closed]:blur-[4px] data-[state=open]:scale-100 data-[state=open]:opacity-100 data-[state=open]:blur-[0px] motion-reduce:transition-none"
      />
      <span className="aui-sr-only sr-only">{tooltip}</span>
    </TooltipIconButton>
  );
});

AssistantModalButton.displayName = "AssistantModalButton";
