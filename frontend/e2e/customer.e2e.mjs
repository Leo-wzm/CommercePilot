import { test, expect } from "@playwright/test";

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
