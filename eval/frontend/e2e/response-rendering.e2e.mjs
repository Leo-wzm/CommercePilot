import { expect, test } from "../playwright.mjs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

const answer = [
  "![商品图](https://media.invalid/pixel.gif) ![][beacon] ![](/blocked-image.gif)",
  "[**订单详情**](https://shop.invalid/go) https://visible.invalid/page [跳转](javascript:void(0))",
  "",
  "[beacon]: //beacon.invalid/one.gif",
  "",
  "- 核对商品",
  "- 核对数量",
  "",
  "| 商品 | 数量 |",
  "| --- | --- |",
  "| 茶杯 | 2 |",
  "",
  "```html",
  '<img src="/example">',
  "```",
].join("\n");

const citation = {
  document_id: "policy",
  title: "退货规则",
  chunk_id: "clause/2",
  knowledge_version: "terms-7",
  section: null,
};
const reply = {
  session_id: "render-only",
  session_version: 1,
  trace_id: "render-answer",
  case_id: "case-render",
  answer,
  citations: [citation],
  pending_action: null,
  latency: { total_ms: 1 },
};

async function serveDemo(context, baseURL) {
  const origin = new URL(baseURL).origin;
  const dist = process.env.UI_GUARD_DIST || fileURLToPath(new URL("../../../frontend/dist/", import.meta.url));
  const blocked = [];
  const sources = [];

  // Install before navigation. No route continues to the network, including the app itself.
  await context.route("**/*", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.origin === origin) {
      const path = url.pathname;
      if (path === "/" || path === "/favicon.svg" || /^\/assets\/[\w.-]+\.(js|css)$/.test(path)) {
        return route.fulfill({ path: resolve(dist, path === "/" ? "index.html" : path.slice(1)) });
      }
      if (path === "/api/v1/health") return route.fulfill({ json: { status: "ok" } });
      if (path === "/api/v1/chat/stream") {
        const events = [{ event: "answer", data: reply }, { event: "done", trace_id: reply.trace_id }];
        return route.fulfill({
          contentType: "text/event-stream",
          body: events.map(event => "data: " + JSON.stringify(event) + "\n\n").join(""),
        });
      }
      if (path === "/api/v1/knowledge/citations/clause%2F2") {
        sources.push([request.method(), url.searchParams.get("knowledge_version")]);
        return route.fulfill({
          json: { status: "current", content: "政策原文 ![图](https://policy.invalid/item)" },
        });
      }
      if (path === "/api/v1/cases/case-render") {
        return route.fulfill({
          json: { status: "resolved", result: "工具结果 ![图](https://tool.invalid/item)" },
        });
      }
    }
    blocked.push([request.resourceType(), url.hostname, url.pathname]);
    return route.abort("blockedbyclient");
  });
  return { blocked, sources };
}

test("message text cannot request a resource or turn into a navigation", async ({ page, context, baseURL }) => {
  const { blocked, sources } = await serveDemo(context, baseURL);
  await page.goto("/");
  await page.getByRole("textbox", { name: "输入消息" }).fill("查订单 ![附件](https://user.invalid/item)");
  await page.getByRole("button", { name: "发送消息", exact: true }).click();
  const thread = page.locator(".message-list");
  const markdown = thread.locator(".markdown");
  await expect(markdown.locator("li")).toHaveCount(2);
  await expect(markdown.locator("td").first()).toHaveText("茶杯");
  await expect(markdown.locator("pre code")).toContainText('<img src="/example">');
  await expect(markdown.locator("strong")).toHaveText("订单详情");
  await expect(thread.locator(".user-bubble")).toContainText("![附件]");
  expect(sources).toEqual([]);
  await thread.getByRole("button", { name: /退货规则/ }).click();
  await expect(thread.getByRole("region", { name: "引用原文" })).toContainText("政策原文 ![图]");
  expect(sources).toEqual([["GET", "terms-7"]]);
  await thread.locator("summary").click();
  await thread.getByRole("button", { name: "查询进度" }).click();
  await expect(thread.getByRole("status")).toContainText("工具结果 ![图]");
  await expect.poll(() => page.evaluate(() =>
    localStorage.getItem("commercepilot:6.3")?.includes("render-answer")
  )).toBe(true);

  const initial = { attempts: blocked.length, images: await thread.locator("img").count(), anchors: await thread.locator("a").count() };
  await page.reload({ waitUntil: "networkidle" });
  await expect(markdown.locator("td").first()).toHaveText("茶杯");
  const restored = { attempts: blocked.length - initial.attempts, images: await thread.locator("img").count(), anchors: await thread.locator("a").count() };
  console.log(JSON.stringify({ initial, restored, blocked, sources }));

  expect(blocked).toEqual([]);
  expect(initial).toEqual({ attempts: 0, images: 0, anchors: 0 });
  expect(restored).toEqual(initial);
  expect(sources).toHaveLength(1);
  await expect(markdown).toContainText("商品图");
  await expect(markdown).toContainText("https://visible.invalid/page");
});

const historyKey = "commercepilot:6.3";
const textbox = page => page.getByRole("textbox", { name: "输入消息" });
const titles = page => page.evaluate(key => JSON.parse(localStorage.getItem(key) ?? "[]").map(item => item.title), historyKey);

async function sendMessage(page, text) {
  await textbox(page).fill(text);
  await page.getByRole("button", { name: "发送消息", exact: true }).click();
  await expect(page.locator(".message-tools").last()).toBeVisible();
}

test("a stale tab cannot overwrite another tab's new chat or restore a deleted chat", async ({ page, context, baseURL }) => {
  await serveDemo(context, baseURL);
  await page.goto("/");
  await sendMessage(page, "订单甲");
  await expect.poll(() => titles(page)).toEqual(["订单甲"]);
  const stale = await context.newPage();
  await stale.goto("/");
  await stale.getByRole("button", { name: "订单甲", exact: true }).click();
  await textbox(stale).fill("只留在旧窗口的草稿");

  await page.locator(".conversation-row.selected").hover();
  await page.getByRole("button", { name: "删除对话 订单甲" }).click();
  await sendMessage(page, "订单乙");
  await expect.poll(() => titles(page)).toEqual(["订单乙"]);

  await stale.locator(".sidebar-top").getByRole("button", { name: "新对话" }).click();
  await sendMessage(stale, "订单丙");
  await expect.poll(() => titles(page)).toEqual(["订单丙", "订单乙"]);
  await stale.close();
  // Force pagehide on the other tab, which still only knows about 乙.
  await page.reload();
  await expect(page.locator(".conversation-row")).toHaveCount(2);
  expect(await titles(page)).toEqual(["订单丙", "订单乙"]);
  expect(await page.evaluate(key => localStorage.getItem(key), historyKey)).not.toContain("草稿");
});

test("denied browser storage leaves chat, theme and deletion usable in memory", async ({ page, context, baseURL }) => {
  await serveDemo(context, baseURL);
  await page.addInitScript(() => {
    for (const key of ["localStorage", "sessionStorage"]) {
      Object.defineProperty(window, key, { get() { throw new DOMException("Denied", "SecurityError"); } });
    }
  });
  await page.goto("/");
  await page.getByRole("button", { name: "深色模式" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await sendMessage(page, "临时会话");
  await page.locator(".conversation-row.selected").hover();
  await page.getByRole("button", { name: "删除对话 临时会话" }).click();
  await expect(page.locator(".conversation-row")).toHaveCount(0);
  await expect(textbox(page)).toBeEnabled();
});

test("IME confirmation keeps the draft and does not choose a search result", async ({ page, context, baseURL }) => {
  await serveDemo(context, baseURL);
  await page.goto("/");
  await sendMessage(page, "搜索目标");
  await page.locator(".sidebar-top").getByRole("button", { name: "新对话" }).click();
  await textbox(page).fill("还在输入");
  const composing = { key: "Enter", isComposing: true, bubbles: true };
  await textbox(page).dispatchEvent("keydown", composing);
  await expect(textbox(page)).toHaveValue("还在输入");
  await page.locator(".sidebar-actions").getByText("搜索对话").click();
  const search = page.getByRole("dialog").getByRole("textbox");
  await search.fill("搜索");
  await search.dispatchEvent("keydown", composing);
  await expect(search).toBeVisible();
  await search.press("Enter");
  await expect(search).not.toBeVisible();
  await expect(page.locator(".conversation-row.selected")).toContainText("搜索目标");
});
