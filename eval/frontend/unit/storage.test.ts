import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { loadConversations, saveChanges } from "../../../frontend/src/lib/storage";
import type { Conversation } from "../../../frontend/src/types";

const key = "commercepilot:6.3";
const chat: Conversation = { id: "a", title: "订单甲", updatedAt: 1, sessionVersion: 1, messages: [] };

function storage() {
  const entries = new Map<string, string>();
  return {
    getItem: (id: string) => entries.get(id) ?? null,
    setItem: vi.fn((id: string, value: string) => entries.set(id, value)),
    removeItem: (id: string) => entries.delete(id),
  };
}

describe("shared conversation history", () => {
  const local = storage();
  beforeEach(() => {
    vi.stubGlobal("window", { localStorage: local, sessionStorage: storage() });
    local.setItem(key, JSON.stringify([chat]));
    local.setItem.mockClear();
  });
  afterEach(() => vi.unstubAllGlobals());

  it("does not write on an unchanged tab or reinsert a removed chat after a delayed answer", () => {
    const original = loadConversations();
    saveChanges(original, original);
    expect(local.setItem).not.toHaveBeenCalled();
    local.removeItem(key);
    saveChanges(original, [{ ...chat, updatedAt: 3, sessionVersion: 2 }]);
    expect(loadConversations()).toEqual([]);
  });

  it("keeps a newer server version when a stale reply and another local chat arrive", () => {
    const original = loadConversations();
    const newer = { ...chat, updatedAt: 2, sessionVersion: 2 };
    local.setItem(key, JSON.stringify([newer]));
    const other = { ...chat, id: "b", updatedAt: 3 };
    saveChanges(original, [other, { ...chat, updatedAt: 4 }]);
    expect(loadConversations()).toEqual([other, newer]);
  });

  it("keeps authenticated or inaccessible sessions out of demo history", () => {
    window.sessionStorage.setItem("customer_token", "test-only");
    expect(loadConversations()).toEqual([]);
    saveChanges([], [chat]);
    vi.stubGlobal("window", { localStorage: local, get sessionStorage() { throw new Error("denied"); } });
    expect(loadConversations()).toEqual([]);
    saveChanges([], [chat]);
    expect(local.setItem).not.toHaveBeenCalled();
  });
});
