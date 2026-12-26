import { test, expect } from "../playwright.mjs";

async function send(page, text) {
  await page.getByRole("textbox", { name: "输入消息" }).fill(text);
  await page.getByRole("button", { name: "发送消息", exact: true }).click();
  await expect(page.getByRole("button", { name: "停止生成", exact: true })).toHaveCount(0, { timeout: 15000 });
}

test("follow-up resolves order, pauses for confirmation, executes and survives reload", async ({ page }) => {
  await page.goto("/");
  await send(page, "查订单 ORD10003");
  await expect(page.locator(".assistant-message").last()).toContainText("ORD10003");
  await send(page, "那帮我取消这单");
  await expect(page.locator(".action-card")).toContainText("ORD10003");
  await expect(page.locator(".action-card")).toContainText("有效至");
  await page.getByRole("button", { name: "确认执行", exact: true }).click();
  await expect(page.locator(".assistant-message").last()).toContainText("已取消", { timeout: 15000 });
  await expect(page.locator(".action-card")).toHaveCount(0);
  await page.reload();
  await page.getByRole("button", { name: "查订单 ORD10003", exact: true }).click();
  await expect(page.locator(".assistant-message").last()).toContainText("已取消");
});

test("a verified service case can be reviewed after looking at another order", async ({page,request}) => {
  const seen=[];
  page.on("request", req => {if(req.url().endsWith("/chat/stream")) seen.push(req.postDataJSON());});
  await page.goto("/");
  await send(page,"帮我申请退货 ORD10002，定制杯印错了");
  const section=page.locator(".case-progress").first();
  const summary=section.locator("summary");
  const id=(await summary.textContent()).split(" ").pop();
  expect(id).toMatch(/^case_[a-f0-9]{32}$/);
  await summary.click();
  await section.getByText("查询进度").click();
  await expect(section.getByRole("status")).toContainText("待补充材料");
  const resume=section.getByRole("button",{name:"继续办理退货"});
  await expect(resume).toHaveCount(0);
  const attach=await request.post("/api/v1/admin/cases/"+id+"/evidence",{
    headers:{"x-admin-token":process.env.CP_FIXTURE_KEY},
    data:{user_id:"u_demo", reference:"test-only"},
  });
  expect(attach.ok()).toBeTruthy();
  await section.getByText("查询进度").click();
  await expect(resume).toBeVisible();
  await send(page,"改查 ORD10001");
  await expect(resume).toHaveCount(0);
  await page.reload();
  await summary.click();
  await section.getByText("查询进度").click();
  await expect(section).toContainText("ORD10002");
  await resume.click();
  await expect(page.locator(".action-card")).toContainText("ORD10002");
  await expect(page.locator(".action-card")).toContainText("定制马克杯");
  expect(seen[2].resume_case.case_id).toBe(id);
  expect(seen[2].resume_case.version).toBeGreaterThan(0);
  expect(seen[2].expected_session_version).toBe(2);
  expect(seen[2].confirm_action_id).toBeUndefined();
  await page.locator(".action-card").getByRole("button",{name:"取消",exact:true}).click();
  await expect(page.locator(".action-card")).toHaveCount(0);
  expect(seen).toHaveLength(3);
});

test("ineligible order has no card and handoff progress survives reload", async ({ page }) => {
  await page.goto("/");
  await send(page,"帮我申请退款 ORD10001");
  await expect(page.locator(".action-card")).toHaveCount(0);
  await send(page,"ORD10002转人工");
  await expect(page.locator(".assistant-message").last()).toContainText("已登记");
  await page.reload();
  await page.locator("summary").last().click();
  await page.getByText("查询进度").last().click();
  await expect(page.getByRole("status").last()).toContainText("已登记");
});

test("policy citation opens the exact published original", async ({ page }) => {
  await page.goto("/");
  await send(page, "普通商品退货政策是什么");
  await expect(page.getByRole("button", { name: /退货/ }).first()).toBeVisible();
  await page.locator(".citation").first().click();
  await expect(page.getByRole("region", { name: "引用原文" })).toContainText("当前有效原文");
  await expect(page.getByRole("region", { name: "引用原文" })).toContainText("退货");
  await expect(page.getByRole("region", { name: "引用原文" })).toContainText("签收");
});

test("lost SSE tail reads committed answer without another chat request", async ({ page }) => {
  let sent = 0;
  let recovered = 0;
  page.on("request", req => { if (req.url().endsWith("/chat/recover")) recovered++; });
  await page.route("**/api/v1/chat/stream", async route => {
    sent++;
    const full = await route.fetch();
    expect((await full.text())).toContain('"answer"');
    await route.fulfill({ status: 200, contentType: "text/event-stream", body: 'data: {"event":"started"}\n\n' });
  });
  await page.goto("/");
  await send(page, "查订单 ORD10001");
  await expect(page.locator(".assistant-message").last()).toContainText("已发货");
  expect(sent).toBe(1);
  expect(recovered).toBe(1);
});


test("another device moves focus; stale view never proposes a cancellation", async ({ page }) => {
  const requests = [];
  page.on("request", r => { if (r.url().endsWith("/chat/stream")) requests.push(r.postDataJSON()); });
  await page.goto("/");
  await send(page, "查订单 ORD10001");
  const current = await page.evaluate(() => sessionStorage.getItem("commercepilot:active:6.3"));
  await expect.poll(async () => page.evaluate(id => JSON.parse(localStorage.getItem("commercepilot:6.3") || "[]")
    .find(c => c.id === id)?.sessionVersion, current)).toBe(1);
  const sid = await page.evaluate(id => JSON.parse(localStorage.getItem("commercepilot:6.3")).find(c => c.id === id).sessionId, current);
  const switchOrder = await page.request.post("/api/v1/chat", { data: {
    user_id: "u_demo", session_id: sid, expected_session_version: 1, message: "查订单 ORD10003"
  }});
  expect(switchOrder.ok()).toBeTruthy();
  expect((await switchOrder.json()).session_version).toBe(2);
  await send(page, "帮我取消这单");
  await expect(page.getByRole("alert")).toContainText("会话已有更新");
  expect(requests).toHaveLength(2);
  expect(requests[1].expected_session_version).toBe(1);
  expect(await page.evaluate(id => sessionStorage.getItem("commercepilot:retry:" + id), current)).toBeNull();
  await expect(page.locator(".action-card")).toHaveCount(0);
  await page.reload();
  await expect(page.getByRole("alert")).toContainText("会话已有更新");
  await page.getByRole("button", { name: "开启新会话" }).click();
  expect(requests).toHaveLength(2);
  await send(page, "查订单 ORD10001");
  expect(requests[2].session_id).toBeUndefined();
  expect(requests[2].idempotency_key).not.toBe(requests[1].idempotency_key);
  await expect(page.locator(".assistant-message").last()).toContainText("ORD10001");
});

test("a missing event tail can reveal a terminal conflict without automatic resubmission",async ({page})=>{
  let posts=0;
  await page.route("**/api/v1/chat/recover",r=>r.fulfill({status:200,json:{status:"superseded",response:null}}));
  await page.route("**/api/v1/chat/stream",r=>{
    posts++;
    return r.fulfill({status:200,contentType:"text/event-stream",body:'data: {"event":"started"}\n\n'});
  });
  await page.goto("/");
  await send(page,"请帮我查一下");
  await expect(page.getByRole("alert")).toContainText("会话已有更新");
  expect(posts).toBe(1);
});

test("transient error preserves key and only explicit retry posts again",async ({page})=>{
  const keys=[];
  await page.route("**/api/v1/chat/recover",r=>r.fulfill({status:200,json:{status:"retry",response:null}}));
  await page.route("**/api/v1/chat/stream",r=>{
    keys.push(r.request().postDataJSON().idempotency_key);
    return keys.length>1 ? r.continue() :
      r.fulfill({status:200,contentType:"text/event-stream",body:'data: {"event":"started"}\n\n'});
  });
  await page.goto("/");
  await send(page,"查订单 ORD10001");
  await expect(page.locator(".message-error")).toBeVisible();
  expect(keys).toHaveLength(1);
  await page.reload();
  await send(page,"查订单 ORD10001");
  await expect(page.locator(".assistant-message").last()).toContainText("ORD10001");
  expect(keys).toHaveLength(2);
  expect(keys[1]).toBe(keys[0]);
});

test("the workbench opens CommercePilot help in place", async ({ page, context }) => {
  await page.goto("/");
  await expect(page).toHaveTitle("CommercePilot");
  await expect(page.locator(".model-title")).toHaveText("CommercePilot");
  await expect(page.locator(".profile-row")).toContainText("CommercePilot");
  await expect(page.locator(".composer-disclaimer")).toContainText("CommercePilot");
  await page.getByRole("button", { name: "说明", exact: true }).click();
  const help = page.getByRole("dialog", { name: "使用 CommercePilot" });
  await expect(help).toContainText("确认卡");
  await help.getByRole("button", { name: "知道了" }).click();
  await expect(help).not.toBeVisible();
  expect(context.pages()).toHaveLength(1);
});

test("order drafts stay in their chat across sidebar, search, new and delete", async ({ page }) => {
  await page.goto("/");
  const input = page.getByRole("textbox", { name: "输入消息" });
  const first = "查订单 ORD10001";
  const second = "查订单 ORD10002";
  const draft = "要退 ORD10001 的商品";
  await send(page, first);
  await input.fill(draft);
  await page.locator(".sidebar-top").getByRole("button", { name: "新对话" }).click();
  await expect(input).toHaveValue("");
  await send(page, second);
  await input.fill("只查物流");
  await page.getByRole("button", { name: first, exact: true }).click();
  await expect(input).toHaveValue(draft);
  await page.locator(".sidebar-actions").getByText("搜索对话").click();
  await page.getByRole("dialog").getByText(second, { exact: true }).click();
  await expect(input).toHaveValue("只查物流");
  await page.locator(".conversation-row.selected").hover();
  await page.getByRole("button", { name: "删除对话 " + second }).click();
  await expect(input).toHaveValue("");
  await page.getByRole("button", { name: first, exact: true }).click();
  await expect(input).toHaveValue(draft);
  await page.reload();
  await expect(input).toHaveValue("");
});

test("an interrupted reply restored without any text stops animating", async ({ page }) => {
  await page.addInitScript(() => {
    const id = "interrupted";
    sessionStorage.setItem("commercepilot:active:6.3", id);
    localStorage.setItem("commercepilot:6.3", JSON.stringify([{
      id, title: "查订单", updatedAt: Date.now(), messages: [
        { id: "question", role: "user", content: "查订单", state: "complete" },
        { id: "reply", role: "assistant", content: "", state: "streaming" },
      ],
    }]));
  });
  await page.goto("/");
  await expect(page.locator(".assistant-message")).toContainText("未收到完整回复");
  await expect(page.locator(".thinking")).toHaveCount(0);
  await expect(page.getByRole("textbox", { name: "输入消息" })).toBeEnabled();
});
