export type Strategy = "direct" | "single" | "multi" | "agent" | "refuse";

export interface Citation {
  document_id: string;
  title: string;
  display_title?: string | null;
  chunk_id: string;
  section: string | null;
  knowledge_version?: string | null;
  document_version?: string | null;
}

export interface ActionProposal {
  action_id: string;
  tool_name: string;
  arguments: Record<string, unknown>;
  risk: string;
  summary: string;
  expires_at?: string | null;
}

export interface ChatResponse {
  case_id?: string | null;
  receipt?: Record<string, unknown> | null;
  outcomes?: {goal: string; status: string; detail?: string}[];
  answer: string;
  session_id: string;
  session_version?: number | null;
  trace_id: string;
  intent: string | null;
  complexity: string | null;
  strategy: Strategy | null;
  citations: Citation[];
  pending_action: ActionProposal | null;
  refused: boolean;
  error_code: string | null;
  latency: { total_ms: number };
}

export interface ChatRequest {
  message: string;
  session_id?: string;
  user_id: string;
  resume_case?: { case_id: string; version: number };
  confirm_action_id?: string;
  idempotency_key?: string;
  expected_session_version?: number;
}

export type StreamEvent =
  | { event: "error"; message: string; status?: "superseded" }
  | { event: "started"; trace_id: string }
  | { event: "node"; node: string; intent?: string; strategy?: Strategy }
  | { event: "token"; text: string }
  | { event: "answer"; data: ChatResponse }
  | { event: "done"; trace_id: string };

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  state: "complete" | "streaming" | "error" | "stopped";
  citations?: Citation[];
  pendingAction?: ActionProposal | null;
  strategy?: Strategy | null;
  caseId?: string;
  traceId?: string;
  latencyMs?: number;
}

export interface Conversation {
  id: string;
  title: string;
  updatedAt: number;
  sessionId?: string;
  sessionVersion?: number;
  stale?: boolean;
  messages: Message[];
}
