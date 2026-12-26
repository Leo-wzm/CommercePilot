import { useCallback, useEffect, useReducer, useRef, useState } from "react";
import type { ChatResponse, Conversation, Message } from "../types";
import { recoverTurn, serviceStatus, streamChat } from "../lib/api";
import { loadConversations, saveChanges, session } from "../lib/storage";

interface State {
  conversations: Conversation[];
  activeId: string | null;
}

type Action =
  | { type: "select"; id: string | null }
  | { type: "delete"; id: string }
  | { type: "start"; conversation: Conversation; user: Message; assistant: Message }
  | { type: "token"; conversationId: string; messageId: string; text: string }
  | { type: "complete"; conversationId: string; messageId: string; response: ChatResponse }
  | { type: "fail"; conversationId: string; messageId: string; message: string; stopped: boolean; confirming: boolean; stale?: boolean }
  | { type: "dismiss"; conversationId: string; messageId: string };

function updateConversation(
  state: State,
  id: string,
  update: (conversation: Conversation) => Conversation,
): State {
  return {
    ...state,
    conversations: state.conversations.map((item) => item.id === id ? update(item) : item),
  };
}

function reducer(state: State, action: Action): State {
  switch (action.type) {
    case "select":
      return { ...state, activeId: action.id };
    case "delete":
      return {
        conversations: state.conversations.filter((item) => item.id !== action.id),
        activeId: state.activeId === action.id ? null : state.activeId,
      };
    case "start": {
      const existing = state.conversations.find((item) => item.id === action.conversation.id);
      const next = existing
        ? { ...existing, updatedAt: Date.now(), messages: [...existing.messages, action.user, action.assistant] }
        : { ...action.conversation, messages: [action.user, action.assistant] };
      return {
        activeId: next.id,
        conversations: [next, ...state.conversations.filter((item) => item.id !== next.id)],
      };
    }
    case "token":
      return updateConversation(state, action.conversationId, (item) => ({
        ...item,
        messages: item.messages.map((message) => message.id === action.messageId
          ? { ...message, content: message.content + action.text }
          : message),
      }));
    case "complete":
      return updateConversation(state, action.conversationId, (item) => ({
        ...item,
        sessionId: action.response.session_id,
        sessionVersion: action.response.session_version ?? undefined,
        updatedAt: Date.now(),
        messages: item.messages.map((message) => message.id === action.messageId
          ? {
              ...message,
              content: action.response.answer,
              state: "complete",
              citations: action.response.citations,
              pendingAction: action.response.pending_action,
              caseId: action.response.case_id ?? undefined,
              strategy: action.response.strategy,
              traceId: action.response.trace_id,
              latencyMs: action.response.latency.total_ms,
            }
          : message),
      }));
    case "fail":
      return updateConversation(state, action.conversationId, (item) => ({
        ...item,
        stale: action.stale || item.stale,
        messages: item.messages.map((message) => message.id === action.messageId
          ? {
              ...message,
              content: action.stopped
                ? action.confirming ? "已停止接收回复。操作可能已提交，请先核对办理状态。" : message.content || "已停止生成。"
                : action.message,
              state: action.stopped ? "stopped" : "error",
            }
          : message),
      }));
    case "dismiss":
      return updateConversation(state, action.conversationId, (item) => ({
        ...item,
        messages: item.messages.map((message) => message.id === action.messageId
          ? { ...message, pendingAction: null }
          : message),
      }));
  }
}

const ACTIVE_KEY = "commercepilot:active:6.3";
const DEMO_USER_ID = import.meta.env.VITE_DEMO_USER_ID || "u_demo";

export function useChat() {
  const [state, dispatch] = useReducer(reducer, undefined, () => ({
    conversations: loadConversations(),
    activeId: session.get(ACTIVE_KEY) ?? null,
  }));
  const stateRef = useRef(state);
  stateRef.current = state;
  const requestRef = useRef<AbortController | null>(null);
  const busyRef = useRef(false);
  const [busy, setBusy] = useState(false);

  const persisted = useRef(state.conversations);
  const persist = useCallback((next: Conversation[]) => {
    saveChanges(persisted.current, next);
    persisted.current = next;
  }, []);

  useEffect(() => {
    session.set(ACTIVE_KEY, state.activeId);
  }, [state.activeId]);

  useEffect(() => {
    if (persisted.current === state.conversations) return;
    if (!busy) return persist(state.conversations);
    const timer = window.setTimeout(() => persist(state.conversations), 300);
    return () => window.clearTimeout(timer);
  }, [busy, persist, state.conversations]);

  useEffect(() => {
    const flush = () => persist(stateRef.current.conversations);
    window.addEventListener("pagehide", flush);
    return () => window.removeEventListener("pagehide", flush);
  }, [persist]);

  useEffect(() => () => requestRef.current?.abort(), []);

  const stop = useCallback(() => requestRef.current?.abort(), []);

  const retry = useRef<{key: string; id: string} | null>(null);
  const send = useCallback(async (raw: string, confirmActionId?: string, selection?: { case_id: string; version: number }) => {
    const text = raw.trim();
    if (!text || text.length > 4000 || busyRef.current) return false;
    const current = stateRef.current;
    const existing = current.conversations.find((item) => item.id === current.activeId);
    if (existing?.stale || (selection && (!existing?.sessionId || existing.sessionVersion === undefined || confirmActionId))) return false;
    const conversation: Conversation = existing ?? {
      id: crypto.randomUUID(),
      title: text.length > 32 ? `${text.slice(0, 32)}…` : text,
      updatedAt: Date.now(),
      messages: [],
    };
    const user: Message = { id: crypto.randomUUID(), role: "user", content: text, state: "complete" };
    const assistant: Message = { id: crypto.randomUUID(), role: "assistant", content: "", state: "streaming" };
    const controller = new AbortController();
    requestRef.current = controller;
    busyRef.current = true;
    setBusy(true);
    dispatch({ type: "start", conversation, user, assistant });

    // Keep the old key shape for pending retries from a pre-version session.
    const identity = [conversation.id, conversation.sessionId, text, confirmActionId];
    if (selection) identity.push(selection.case_id, String(selection.version));
    const key = JSON.stringify(conversation.sessionVersion === undefined
      ? identity : [...identity, conversation.sessionVersion]);
    const retryKey = "commercepilot:retry:" + conversation.id;
    const demo = session.get("customer_token") === null;
    const saved = demo ? session.get(retryKey) : null;
    let requestId = retry.current?.key === key ? retry.current.id : user.id;
    if (saved) {
      try {
        const prior = JSON.parse(saved);
        if (prior?.key === key && typeof prior.id === "string") requestId = prior.id;
      } catch { /* Ignore malformed local state. */ }
    }
    retry.current = {key, id: requestId};
    if (demo) {
      session.set(retryKey, JSON.stringify(retry.current));
      session.set(ACTIVE_KEY, conversation.id);
      if (!existing) persist([{ ...conversation, messages: [user, assistant] }, ...current.conversations]);
    }
    const payload = {
      message: text,
      user_id: DEMO_USER_ID,
      idempotency_key: requestId,
      ...(conversation.sessionId ? { session_id: conversation.sessionId } : {}),
      ...(conversation.sessionId && conversation.sessionVersion !== undefined
        ? { expected_session_version: conversation.sessionVersion } : {}),
      ...(selection ? { resume_case: selection } : {}),
      ...(confirmActionId ? { confirm_action_id: confirmActionId } : {}),
    };
    let answered = false;
    let changed = false;
    let published = false;
    const clearRetry = () => {
      retry.current = null;
      session.set(retryKey, null);
    };
    const complete = (response: ChatResponse) => {
      if (answered) return;
      answered = true;
      clearRetry();
      dispatch({ type: "complete", conversationId: conversation.id, messageId: assistant.id, response });
    };
    try {
      await streamChat(payload, (event) => {
        if (event.event === "error") {
          changed = event.status === "superseded";
          throw new Error(event.message);
        }
        if (event.event === "token" && !answered) {
          published = true;
          dispatch({ type: "token", conversationId: conversation.id, messageId: assistant.id, text: event.text });
        }
        if (event.event === "answer") complete(event.data);
      }, controller.signal);
      if (!answered) throw new Error("连接已断开，目前无法确认处理结果。请用原消息重试或查询进度。");
      return true;
    } catch (error) {
      if (answered) return true;
      // A token is emitted only after the DB transaction commits. Stopping
      // delivery then warrants one read-only receipt lookup, never a new turn.
      const stopped = controller.signal.aborted;
      if (!changed && (!stopped || published)) {
        const signal = stopped ? AbortSignal.timeout(1800) : controller.signal;
        const saved = await recoverTurn(payload, signal, stopped).catch(() => null);
        if (saved === "superseded") changed = true;
        else if (saved) {
          complete(saved);
          return true;
        }
      }
      if (changed) clearRetry();
      if (!answered) {
        dispatch({
          type: "fail",
          conversationId: conversation.id,
          messageId: assistant.id,
          stopped: controller.signal.aborted && !changed,
          stale: changed,
          confirming: Boolean(confirmActionId),
          message: changed ? "会话已更新，本次请求没有执行。"
            : error instanceof Error ? error.message : "请求失败，请稍后重试。",
        });
      }
      return false;
    } finally {
      requestRef.current = null;
      busyRef.current = false;
      setBusy(false);
    }
  }, [persist]);

  const select = useCallback((id: string | null) => {
    stop();
    dispatch({ type: "select", id });
  }, [stop]);

  const remove = useCallback((id: string) => {
    if (stateRef.current.activeId === id) stop();
    session.set("commercepilot:retry:" + id, null);
    dispatch({ type: "delete", id });
  }, [stop]);

  const dismissAction = useCallback(async (conversationId: string, messageId: string, revoke=false) => {
    if (revoke) {
      const conversation = stateRef.current.conversations.find(c => c.id === conversationId);
      const action = conversation?.messages.find(m => m.id === messageId)?.pendingAction;
      if (!action || !conversation?.sessionId) return;
      try {
        const result = await serviceStatus("actions",action.action_id,conversation.sessionId,DEMO_USER_ID,true);
        if (result.status !== "revoked") window.alert("确认卡当前状态为 " + result.status + "，请查看服务单进度。");
      } catch {
        window.alert("未能确认撤销，请重试。");
        return;
      }
    }
    dispatch({ type: "dismiss", conversationId, messageId });
  }, []);

  const active = state.conversations.find((item) => item.id === state.activeId) ?? null;
  return {
    conversations: state.conversations,
    active,
    busy,
    send,
    stop,
    select,
    remove,
    dismissAction,
  };
}
