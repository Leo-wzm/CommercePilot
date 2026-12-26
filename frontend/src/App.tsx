import { useEffect, useRef, useState } from "react";
import { ArrowDown, CircleHelp, Menu, PanelLeftOpen } from "lucide-react";
import { checkHealth } from "./lib/api";
import { local } from "./lib/storage";
import { useChat } from "./hooks/useChat";
import { Composer } from "./components/Composer";
import { Logo } from "./components/Logo";
import { MessageView } from "./components/MessageView";
import { SearchDialog } from "./components/SearchDialog";
import { Sidebar } from "./components/Sidebar";
import type { ActionProposal } from "./types";

const SUGGESTIONS = [
  { icon: "↗", title: "退货政策", prompt: "定制商品过了七天，但有质量问题还能退吗？" },
  { icon: "◎", title: "物流进度", prompt: "帮我查一下 ORD10001 的物流进度" },
  { icon: "◇", title: "支付与发票", prompt: "电子发票一般多久可以开具？" },
  { icon: "✳", title: "售后处理", prompt: "退货申请需要提供哪些信息？" },
];

function App() {
  const chat = useChat();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);
  // Unsent order details stay in memory and belong only to their conversation.
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const draftId = chat.active?.id ?? "";
  const draft = drafts[draftId] ?? "";
  const helpRef = useRef<HTMLDialogElement>(null);
  function setDraft(text: string, id = draftId) {
    setDrafts(current => {
      const next = { ...current };
      if (text) next[id] = text;
      else delete next[id];
      return next;
    });
  }
  const [healthy, setHealthy] = useState<boolean | null>(null);
  const [theme, setTheme] = useState<"light" | "dark">(() => local.get("adaptive-rag-theme") === "dark" ? "dark" : "light");
  const inputRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    local.set("adaptive-rag-theme", theme);
  }, [theme]);
  useEffect(() => {
    const controller = new AbortController();
    void checkHealth(controller.signal).then(setHealthy);
    return () => controller.abort();
  }, []);
  useEffect(() => {
    function onKey(event: globalThis.KeyboardEvent) {
      if (helpRef.current?.open || event.isComposing || event.keyCode === 229) return;
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") { event.preventDefault(); setSearchOpen(true); }
      if (event.key === "Escape") { setSearchOpen(false); setSidebarOpen(false); }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  function newChat() {
    chat.select(null);
    setDraft("", "");
    setSidebarOpen(false);
    window.setTimeout(() => inputRef.current?.focus(), 0);
  }

  function selectChat(id: string) {
    if (chat.active?.id !== id) chat.select(id);
    setSidebarOpen(false);
    setSearchOpen(false);
  }

  function removeChat(id: string) {
    setDraft("", id);
    if (id === chat.active?.id) setDraft("", "");
    chat.remove(id);
  }
  function suggest(prompt: string) { setDraft(prompt); inputRef.current?.focus(); }
  function confirm(action: ActionProposal, messageId: string) {
    if (!chat.active) return;
    const conversationId = chat.active.id;
    void chat.send("确认执行", action.action_id).then((succeeded) => {
      if (succeeded) chat.dismissAction(conversationId, messageId);
    });
  }

  return <div className={`app-shell ${sidebarCollapsed ? "sidebar-collapsed" : ""}`}>
    <Sidebar conversations={chat.conversations} activeId={chat.active?.id ?? null} open={sidebarOpen} onClose={() => { setSidebarOpen(false); setSidebarCollapsed(true); }} onNew={newChat} onSelect={selectChat} onRemove={removeChat} onSearch={() => setSearchOpen(true)} onTheme={() => setTheme(theme === "light" ? "dark" : "light")} theme={theme} />
    <main className="main-panel">
      <header className="topbar">
        <button className="icon-button open-sidebar" aria-label="打开侧栏" title="打开侧栏" onClick={() => { setSidebarCollapsed(false); setSidebarOpen(true); }}>{sidebarCollapsed ? <PanelLeftOpen size={20} /> : <Menu size={20} />}</button>
        <span className="model-title">CommercePilot</span>
        <div className="topbar-right"><span className={`connection-pill ${healthy === false ? "offline" : ""}`}><span />{healthy === null ? "连接中" : healthy ? "已连接" : "服务未连接"}</span><button className="icon-button help-button" title="说明" aria-label="说明" onClick={() => helpRef.current?.showModal()}><CircleHelp size={19} /></button></div>
      </header>
      {chat.active ? <div className="chat-content"><MessageView conversation={chat.active} busy={chat.busy}
            onResume={(case_id, version) => void chat.send("继续办理退货", undefined, { case_id, version })}
            onConfirm={confirm} onCancel={(messageId) => void chat.dismissAction(chat.active!.id, messageId,true)} /></div>
        : <div className="welcome"><div className="welcome-inner"><Logo /><h1>有什么可以帮忙的？</h1><p>让知识、订单与售后服务在一次对话中自然协作。</p><div className="suggestions">{SUGGESTIONS.map((item) => <button key={item.title} onClick={() => suggest(item.prompt)}><span className="suggestion-icon">{item.icon}</span><span><strong>{item.title}</strong><small>{item.prompt}</small></span><ArrowDown size={15} /></button>)}</div></div></div>}
      {chat.active?.stale ?
        <aside className="stale-session" role="alert">
          <div><strong>此会话已有更新</strong><p>为避免操作另一笔订单，请核对订单号后在新会话中重新说明需求。</p></div>
          <button type="button" onClick={newChat}>开启新会话</button>
        </aside> : <Composer busy={chat.busy} onSend={(message) => void chat.send(message)} onStop={chat.stop} draft={draft} onDraft={setDraft} inputRef={inputRef} />}
    </main>
    <dialog className="help-dialog" ref={helpRef} aria-labelledby="help-title">
      <h2 id="help-title">使用 CommercePilot</h2>
      <p>查询订单时请提供订单号。查看政策时，点击回答下方的来源可以核对原文。</p>
      <p>办理退货、退款或取消订单前，请核对确认卡中的信息。回复中断后，先查询订单或服务单进度，再决定是否重试。</p>
      <form method="dialog"><button type="submit">知道了</button></form>
    </dialog>
    {searchOpen && <SearchDialog conversations={chat.conversations} onClose={() => setSearchOpen(false)} onSelect={selectChat} />}
  </div>;
}

export default App;
