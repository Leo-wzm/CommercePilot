import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { MessageView } from "../../../frontend/src/components/MessageView";
import type { Conversation } from "../../../frontend/src/types";

function renderMessage(content: string, state: "complete" | "streaming" | "stopped" | "error" = "complete") {
  const conversation: Conversation = {
    id: "render-only",
    title: "订单",
    updatedAt: 0,
    messages: [
      { id: "question", role: "user", content: "![我的图片](https://user.invalid/one)", state: "complete" },
      { id: "answer", role: "assistant", content, state },
    ],
  };
  return renderToStaticMarkup(
    <MessageView conversation={conversation} busy={false} onConfirm={() => {}} onCancel={() => {}} />,
  );
}

describe("answer presentation", () => {
  it.each(["streaming", "complete", "stopped", "error"] as const)(
    "keeps media and link text inert while the message is %s",
    (state) => {
      const html = renderMessage([
        "![商品说明](https://media.invalid/pixel?source=chat) ![](/api/v1/pixel) ![][beacon]",
        "[**查看订单**](https://shop.invalid/go) [同站链接](/redirect) [脚本](javascript:void(0))",
        "[数据](data:text/plain,notice) [邮件](mailto:user@example.invalid) https://visible.invalid/order",
        "",
        "[beacon]: //image.invalid/hidden",
        "",
        '<img src="https://raw.invalid/loading"> <iframe src="/frame"></iframe>',
      ].join("\n"), state);
      expect(html).not.toMatch(/<(?:a|img|link|iframe|object|embed|source|video|audio|script)\b/i);
      expect(html).not.toMatch(/\s(?:href|src|srcset|poster)=/i);
      expect(html).toContain("![我的图片](https://user.invalid/one)");
      expect(html).toContain("商品说明");
      expect(html).toContain("<strong>查看订单</strong>");
      expect(html).toContain("同站链接");
      expect(html).toContain("脚本");
      expect(html).toContain("数据");
      expect(html).toContain("邮件");
      expect(html).toContain("https://visible.invalid/order");
    },
  );

  it("preserves lists, tables and literal HTML examples inside fenced code", () => {
    const html = renderMessage([
      "- 第一项",
      "- 第二项",
      "",
      "| 商品 | 数量 |",
      "| --- | --- |",
      "| 茶杯 | 2 |",
      "",
      "```html",
      '<img src="/example">',
      "```",
    ].join("\n"));
    expect(html).toContain("<li>第二项</li>");
    expect(html).toContain("<table>");
    expect(html).toContain("<td>茶杯</td>");
    expect(html).toContain('<pre><code class="language-html">');
    expect(html).toContain("&lt;img src=");
    expect(html).not.toContain("<img ");
  });
  it("shows the answer and source without internal timing or route metadata", () => {
    const conversation: Conversation = {
      id: "chat-1",
      title: "退货政策",
      updatedAt: 0,
      messages: [{
        id: "answer-1",
        role: "assistant",
        state: "complete",
        content: "根据退货规则，质量问题可以申请售后。",
        strategy: "multi",
        latencyMs: 4200,
        citations: [{ chunk_id: "chunk-1", document_id: "policy-1", title: "退货规则", section: null }],
      }],
    };
    const html = renderToStaticMarkup(
      <MessageView conversation={conversation} busy={false} onConfirm={() => {}} onCancel={() => {}} />,
    );
    expect(html).toContain("质量问题可以申请售后");
    expect(html).toContain("退货规则");
    expect(html).not.toContain("多跳检索");
    expect(html).not.toContain("4.2 秒");
  });
});
