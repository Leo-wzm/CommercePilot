import type { Conversation, Message } from "../types";

const KEY = "commercepilot:6.3";
const MAX_CONVERSATIONS = 50;
const MAX_MESSAGES = 100;

// Browser policy can deny even the window.localStorage getter. Distinguish
// inaccessible session data (undefined) from an absent customer token (null).
function browserStore(name: "localStorage" | "sessionStorage") {
  return {
    get(key: string) {
      try { return window[name].getItem(key); } catch { return undefined; }
    },
    set(key: string, value: string | null) {
      try {
        if (value === null) window[name].removeItem(key);
        else window[name].setItem(key, value);
      } catch { /* Quota or privacy restrictions leave this tab in memory. */ }
    },
  };
}

export const local = browserStore("localStorage");
export const session = browserStore("sessionStorage");

function readHistory(): Conversation[] | undefined {
  if (session.get("customer_token") !== null) return;
  const raw = local.get(KEY);
  if (raw === undefined) return;
  if (raw === null) return [];
  try {
    const value: unknown = JSON.parse(raw);
    if (Array.isArray(value)) return value.filter(isConversation).slice(0, MAX_CONVERSATIONS);
  } catch { /* Leave unreadable history untouched. */ }
}

export function loadConversations(): Conversation[] {
  return (readHistory() ?? []).map((item) => ({
    ...item,
    messages: item.messages.slice(-MAX_MESSAGES).map((message) => ({
      ...message,
      state: message.state === "streaming" ? "stopped" : message.state,
    })),
  }));
}

// The reducer preserves object identity for unchanged chats. Apply just this
// tab's edits to the latest shared list, including explicit deletions.
export function saveChanges(previous: Conversation[], next: Conversation[]): void {
  if (previous === next) return;
  const history = readHistory();
  if (!history) return;
  const latest = new Map(history.map(item => [item.id, item]));
  const before = new Map(previous.map(item => [item.id, item]));
  for (const item of next) {
    const old = before.get(item.id);
    before.delete(item.id);
    if (old === item) continue;
    const stored = latest.get(item.id);
    if (old && !stored) continue; // Deleted or evicted in another tab.
    if ((stored?.sessionVersion ?? 0) > (item.sessionVersion ?? 0)) continue;
    latest.set(item.id, { ...item, messages: item.messages.slice(-MAX_MESSAGES) });
  }
  for (const id of before.keys()) latest.delete(id);
  const merged = [...latest.values()].sort((a, b) => b.updatedAt - a.updatedAt);
  local.set(KEY, JSON.stringify(merged.slice(0, MAX_CONVERSATIONS)));
}

function isConversation(value: unknown): value is Conversation {
  if (typeof value !== "object" || value === null) return false;
  const item = value as Record<string, unknown>;
  return typeof item.id === "string" && typeof item.title === "string" &&
    typeof item.updatedAt === "number" && Array.isArray(item.messages) &&
    item.messages.every(isMessage);
}

function isMessage(value: unknown): value is Message {
  if (typeof value !== "object" || value === null) return false;
  const item = value as Record<string, unknown>;
  return typeof item.id === "string" &&
    (item.role === "user" || item.role === "assistant") &&
    typeof item.content === "string" && typeof item.state === "string";
}
