import { serviceStatus } from "../lib/api";
import { useEffect, useRef, useState } from "react";
import { Check, Copy, ShieldCheck } from "lucide-react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import type { ActionProposal, Citation, Conversation, Message } from "../types";
import { Logo } from "./Logo";
import { loadCitation } from "../lib/api";

// Markdown is untrusted. Only the separate application controls may fetch sources or take actions.
const answerComponents: Components = {
  a: ({ children }) => <>{children}</>,
  img: ({ alt }) => <>{alt}</>,
};

function CitationList({ citations }: { citations: Citation[] }) {
  const [detail, setDetail] = useState<{content: string; status: string} | null>(null);
  const [error, setError] = useState<string | null>(null);
  const latestRequest = useRef(0);
  async function open(citation: Citation) {
    const request = ++latestRequest.current;
    setError(null);
    setDetail(null);
    try { const result = await loadCitation(citation); if (request === latestRequest.current) setDetail(result); }
    catch (failure) { if (request === latestRequest.current) setError(failure instanceof Error ? failure.message : "加载失败"); }
  }
  const unique = citations.filter((item, index, all) => all.findIndex((other) => other.chunk_id === item.chunk_id) === index);
  if (!unique.length) return null;
  return <div className="citation-list" aria-label="回答来源">
    <span className="citation-heading">来源</span>
    {unique.map((item, index) => <button type="button" className="citation" key={`${item.knowledge_version}:${item.chunk_id}`} title={`${item.document_id} · ${item.document_version ?? "旧格式引用"}`} onClick={() => void open(item)}>
      <span className="citation-index">{index + 1}</span><span>{item.display_title || item.title}{item.section ? ` · ${item.section}` : ""}</span>
    </button>)}
    {detail && <div className="citation-detail" role="region" aria-label="引用原文"><strong>{({current: "当前有效原文", superseded: "历史原文：政策已更新", withdrawn: "历史原文：资料已撤下"} as Record<string, string>)[detail.status] ?? detail.status}</strong><p>{detail.content}</p><button type="button" onClick={() => setDetail(null)}>收起</button></div>}
    {error && <p role="alert">{error}</p>}
  </div>;
}

function ActionCard({ action, session, onConfirm, onCancel, disabled }: { action: ActionProposal; session?: string; onConfirm: () => void; onCancel: () => void; disabled: boolean }) {
  const [state, setState] = useState("checking");
  useEffect(() => {
    if (!session || disabled) return;
    let active = true;
    let generation = 0;
    const refresh = () => {
      const current = ++generation;
      setState("checking");
      serviceStatus("actions", action.action_id, session, import.meta.env.VITE_DEMO_USER_ID || "u_demo")
        .then(data => { if (active && current === generation) setState(data.status); })
        .catch(() => { if (active && current === generation) setState("unavailable"); });
    };
    refresh();
    window.addEventListener("focus", refresh);
    const timer = action.expires_at ? window.setTimeout(refresh, Math.max(500, Date.parse(action.expires_at) - Date.now() + 500)) : undefined;
    return () => { active = false; window.removeEventListener("focus", refresh); window.clearTimeout(timer); };
  }, [session, disabled, action.action_id, action.expires_at]);
  if (state !== "pending") return <small role="status">确认卡 · {statusNames[state] ?? state}</small>;
  return <div className="action-card">
    <div className="action-icon"><ShieldCheck size={19} /></div>
    <div className="action-content"><strong>需要你的确认</strong><p>{action.summary}</p>
      {action.expires_at && <small>有效至 {new Date(action.expires_at).toLocaleString()}</small>}
      <div className="action-buttons"><button className="confirm-button" disabled={disabled} onClick={onConfirm}>确认执行</button><button className="cancel-button" disabled={disabled} onClick={onCancel}>取消</button></div>
    </div>
  </div>;
}

interface MessageViewProps {
  conversation: Conversation;
  busy: boolean;
  onConfirm: (action: ActionProposal, messageId: string) => void;
  onResume?: (id: string, version: number) => void;
  onCancel: (messageId: string) => void;
}

export function MessageView({ conversation, busy, onConfirm, onCancel, onResume }: MessageViewProps) {
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement>(null);
  useEffect(() => { endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" }); }, [conversation.messages]);

  async function copy(message: Message) {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopiedId(message.id);
      window.setTimeout(() => setCopiedId(null), 1800);
    } catch { /* Clipboard can be unavailable on insecure origins. */ }
  }

  return <div className="message-list" aria-label="对话内容">
    {conversation.messages.map((message) => message.role === "user"
      ? <div className="message user-message" key={message.id}><div className="user-bubble">{message.content}</div></div>
      : <div className="message assistant-message" key={message.id}>
          <div className="assistant-avatar"><Logo small /></div>
          <div className="assistant-body">
            {message.content ? (
              <div className={`markdown ${message.state === "error" ? "message-error" : ""}`}>
                <ReactMarkdown
                  remarkPlugins={[remarkGfm]}
                  skipHtml
                  components={answerComponents}
                  urlTransform={() => null}
                >
                  {message.content}
                </ReactMarkdown>
              </div>
            ) : message.state === "streaming"
              ? <div className="thinking"><span /><span /><span /></div>
              : <p>未收到完整回复，请先核对订单或服务单进度。</p>}
            {message.state === "complete" && <>
              <CitationList citations={message.citations ?? []} />
              {message.caseId && conversation.sessionId && <ServiceProgress id={message.caseId} session={conversation.sessionId}
                revision={conversation.sessionVersion} disabled={busy || !!conversation.stale} onResume={onResume} />}
              {!conversation.stale && message.pendingAction && <ActionCard session={conversation.sessionId} action={message.pendingAction} disabled={busy} onConfirm={() => onConfirm(message.pendingAction!, message.id)} onCancel={() => onCancel(message.id)} />}
              <div className="message-tools"><button aria-label="复制回答" title="复制回答" onClick={() => void copy(message)}>{copiedId === message.id ? <Check size={16} /> : <Copy size={16} />}</button></div>
            </>}
            {message.state === "stopped" && <span className="message-note">生成已停止</span>}
          </div>
        </div>)}
    <div ref={endRef} />
  </div>;
}


const statusNames: Record<string,string> = {
  checking:"核对中", completed:"已处理",unavailable:"暂无法核实，请刷新重试",pending:"待确认",registered:"已登记",claimed:"坐席已领取",resolved:"人工已处理",
  existing:"已有申请，无需重复提交",stale:"办理条件已变化，请重新申请",handoff:"人工已接手",
  submitted:"已提交",failed:"未完成",revoked:"已撤销",expired:"已过期",superseded:"已替代",needs_information:"待补充材料"
};

function ServiceProgress({ id, session, revision, disabled, onResume }: {
  id: string;
  session: string;
  revision?: number;
  disabled: boolean;
  onResume?: (id: string, version: number) => void;
}) {
  const [status, setStatus] = useState("");
  const [ready, setReady] = useState<{ version: number; revision: number; order: string }>();
  const [checking, setChecking] = useState(false);

  async function check() {
    setChecking(true);
    setReady(undefined);
    try {
      const data = await serviceStatus("cases", id, session, import.meta.env.VITE_DEMO_USER_ID || "u_demo");
      const resume = data.resume_version;
      const stage = data.status === "needs_information" && data.verified
        ? "材料已核验" : (statusNames[data.status] ?? data.status);
      setStatus(stage + (typeof data.result === "string" ? " · " + data.result : ""));
      if (data.status === "needs_information" && data.verified && data.order_id && revision !== undefined
          && typeof resume === "number" && Number.isSafeInteger(resume) && resume > 0) {
        setReady({ version: resume, revision, order: data.order_id });
      }
    } catch {
      setStatus("进度暂不可用，请重试。");
    } finally {
      setChecking(false);
    }
  }

  return <details className="case-progress">
    <summary>服务单 {id}</summary>
    <div className="case-controls">
      <button type="button" disabled={checking || disabled} onClick={() => void check()}>
        {checking ? "查询中…" : "查询进度"}
      </button>
      <span role="status">{status}</span>
    </div>
    {ready && ready.revision === revision && onResume && (
      <div className="case-review">
        <p>订单 {ready.order} · 核对商品和件数后，再确认是否提交。</p>
        <button type="button" className="cancel-button" disabled={disabled || checking} onClick={() => {
          setReady(undefined);
          onResume(id, ready.version);
        }}>继续办理退货</button>
      </div>
    )}
  </details>;
}
