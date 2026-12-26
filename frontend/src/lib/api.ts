import type { ChatRequest, ChatResponse, Citation, StreamEvent } from "../types";
import { SseDecoder } from "./sse";
import { session } from "./storage";

const API_BASE = import.meta.env.VITE_API_BASE ?? "";

export async function loadCitation(citation: Citation): Promise<{content: string; status: string}> {
  if (!citation.knowledge_version) throw new Error("旧格式引用没有版本信息，无法核验原文。");
  const response = await fetch(`${API_BASE}/api/v1/knowledge/citations/${encodeURIComponent(citation.chunk_id)}?knowledge_version=${encodeURIComponent(citation.knowledge_version)}`);
  if (!response.ok) throw new Error("暂时无法加载引用原文。");
  return response.json();
}

export async function checkHealth(signal?: AbortSignal): Promise<boolean> {
  try {
    const response = await fetch(`${API_BASE}/api/v1/health`, { signal });
    return response.ok;
  } catch {
    return false;
  }
}

function authHeaders(): Record<string,string> {
  const token = session.get("customer_token");
  return token ? { Authorization: "Bearer " + token } : {};
}

export async function serviceStatus(kind: "cases" | "actions", id: string, session: string, user: string, revoke=false) {
  const params = new URLSearchParams({session_id: session, user_id: user});
  const url = API_BASE + "/api/v1/" + kind + "/" + encodeURIComponent(id) + (revoke ? "/revoke" : "") + "?" + params;
  const response = await fetch(url, { method: revoke ? "POST" : "GET", headers: authHeaders() });
  if (!response.ok) throw new Error("服务单状态暂不可用，请重试。");
  return response.json() as Promise<{status: string; result?: unknown; verified?: boolean; resume_version?: number; order_id?: string}>;
}

export async function streamChat(
  payload: ChatRequest,
  onEvent: (event: StreamEvent) => void,
  signal: AbortSignal,
): Promise<void> {
  const response = await fetch(`${API_BASE}/api/v1/chat/stream`, {
    method: "POST",
    headers: { ...authHeaders(), "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(payload),
    signal,
  });
  if (!response.ok) {
    let message = `请求失败（HTTP ${response.status}）`;
    try {
      const error: unknown = await response.json();
      if (typeof error === "object" && error !== null && "message" in error) {
        message = String(error.message);
      }
    } catch { /* Use the HTTP status when no JSON error body is available. */ }
    throw new Error(message);
  }
  if (!response.body) throw new Error("浏览器不支持流式响应");

  const reader = response.body.getReader();
  const decoder = new SseDecoder();
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      for (const event of decoder.feed(value)) onEvent(event);
    }
    for (const event of decoder.finish()) onEvent(event);
  } finally {
    reader.releaseLock();
  }
}


/** The server matches the entire request. This path cannot execute a customer operation. */
export async function recoverTurn(payload: ChatRequest, signal: AbortSignal, once = false): Promise<ChatResponse | "superseded" | null> {
  if (!payload.idempotency_key || signal.aborted) return null;
  for (const delay of once ? [0] : [0, 250, 650, 1200]) {
    if (delay) await new Promise(resolve => window.setTimeout(resolve, delay));
    if (signal.aborted) return null;
    const response = await fetch(API_BASE + "/api/v1/chat/recover", {
      method: "POST",
      headers: { ...authHeaders(), "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: AbortSignal.any([signal, AbortSignal.timeout(3000)]),
    });
    if (!response.ok) return null;
    const data = await response.json() as { status: "done" | "running" | "retry" | "superseded"; response: ChatResponse | null };
    if (data.status === "superseded") return "superseded";
    if (data.status !== "running") return data.status === "done" ? data.response : null;
  }
  return null;
}
