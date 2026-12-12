const assert = require("node:assert/strict");

module.exports = async function verifyConversations(browser, file) {
  const ctx = await browser.newContext({offline:true, reducedMotion:"reduce", serviceWorkers:"block", viewport:{width:1560,height:960}});
  const page = await ctx.newPage(), errors = [], remote = [];
  ctx.on("request", req => { if (/^https?:/.test(req.url())) remote.push(req.url()); });
  page.on("pageerror", err => errors.push(err.message));
  const ids = () => page.evaluate(() => activeConversations().map(c => c.id));
  const windowFor = id => page.locator(id === "httpx" ? "#w-chat" : "#w-chat-"+id);
  async function typeAndSend(win, text) {
    const draft = win.locator(".composer input");
    await draft.fill(text); await draft.press("Enter");
  }
  try {
    await page.goto(file);
    await page.locator("#sphere").focus(); await page.keyboard.press("3"); await page.locator("#pin").click();
    const first = windowFor("httpx");
    await first.locator("input").fill("仅属于甲的草稿");
    await page.locator("#newConversation").click();
    const secondId = (await ids()).at(-1), second = windowFor(secondId);
    assert.notEqual(secondId,"httpx");
    await typeAndSend(second,"乙的实验笔记");
    await second.locator("input").fill("仅属于乙的草稿");
    assert.equal(await first.locator("input").inputValue(),"仅属于甲的草稿");
    assert.ok(!(await first.locator(".chatLog").innerText()).includes("乙的实验笔记"));
    await first.locator("[data-locate]").click();
    const office = page.locator("#w-office"), map = office.locator(".mapViewport");
    assert.equal(await office.locator(".plot").count(),2);
    const start = await map.boundingBox();
    const initial = await page.evaluate(() => [officeView.x,officeView.y,camera.yaw]);
    await page.mouse.move(start.x+8,start.y+12); await page.mouse.down();
    await page.mouse.move(start.x+67,start.y+48,{steps:8}); await page.mouse.up();
    const moved = await page.evaluate(() => [officeView.x,officeView.y,camera.yaw]);
    assert.deepEqual(moved,[initial[0]+59,initial[1]+36,initial[2]]);
    await office.locator("select").selectOption("httpx");
    await office.locator('[data-run="run-httpx"]').click();
    await office.locator('[data-event-id="run-httpx-event-3"]').click();
    assert.match(await office.locator(".evidence").innerText(),/2 passed/);
    const scope = await page.evaluate(id => {const c=conversations.get(id);return {conversationId:id,taskId:c.taskId,runId:c.currentRunId};},secondId);
    await page.evaluate(({scope}) => {
      const entry={id:"late-b",sequence:3,time:"稍后",title:"乙的迟到事件",evidence:"乙独有回执",evidenceId:"ref-b"};
      const usage={revision:2,limit:10000,confirmed:84,reserved:200,unknown:200};
      if (acceptRunUpdate({...scope,conversationId:"httpx"},entry,usage)) throw Error("错误归属被受理");
      if (!acceptRunUpdate(scope,entry,usage) || acceptRunUpdate(scope,entry,usage)) throw Error("投递去重失败");
      if (acceptRunUpdate(scope,null,{...usage,revision:1,confirmed:700})) throw Error("旧用量覆盖了新快照");
    },{scope});
    assert.match(await office.locator(".evidence").innerText(),/2 passed/);
    assert.doesNotMatch(await first.locator(".usage").innerText(),/未知 200/);
    assert.match(await second.locator(".usage").innerText(),/可用 9,716/);
    await second.locator("[data-locate]").click();
    await office.locator('[data-run="'+scope.runId+'"]').click();
    await office.getByRole("button",{name:/乙的迟到事件/}).click();
    assert.equal(await office.locator(".evidence").innerText(),"乙独有回执");
    await page.reload();
    assert.equal(await windowFor(secondId).locator("input").inputValue(),"仅属于乙的草稿");
    assert.equal(await windowFor("httpx").locator("input").inputValue(),"仅属于甲的草稿");
    assert.equal(await office.locator(".evidence").innerText(),"乙独有回执");
    const firstTwo = await page.evaluate(() => activeConversations().map(c => [c.id,c.plot]));
    for (let i=2;i<10;i++) await page.locator("#newConversation").click();
    assert.equal((await ids()).length,10);
    assert.equal(await page.locator("#newConversation").isDisabled(),true);
    await page.locator("#newConversation").evaluate(el=>el.click());
    assert.equal(await page.evaluate(()=>tiles.filter(t=>byId[t.id]?.kind==="chat").length),10);
    assert.deepEqual(await page.evaluate(()=>activeConversations().slice(0,2).map(c=>[c.id,c.plot])),firstTwo);
    await windowFor(secondId).locator("[data-remove]").click();
    assert.equal((await ids()).length,9);
    assert.equal(await page.locator("#newConversation").isEnabled(),true);
    await page.locator("#newConversation").click();
    const occupant = await page.evaluate(() => listSelection);
    const replacement = windowFor(occupant);
    assert.notEqual(occupant,secondId);
    assert.equal(await page.evaluate(id => conversations.get(id).slot,occupant),1);
    await typeAndSend(replacement,"丙占用原球面位置");
    const delivered = await page.evaluate(scope => acceptRunUpdate(scope,{id:"archived-b",
      sequence:4,time:"稍后",title:"乙归档后的回执",evidence:"仍属于乙",evidenceId:"ref-archived-b"},
      {revision:3,limit:10000,confirmed:105,reserved:0,unknown:0}),scope);
    assert.equal(delivered,true);
    assert.doesNotMatch(await replacement.locator(".usage").innerText(),/已用 105/);
    assert.doesNotMatch(await replacement.locator(".chatLog").innerText(),/乙/);
    await replacement.locator("[data-remove]").click();
    await page.evaluate(()=>{for(const id of Object.keys(windowsState))closeWindow(id,true);});
    await page.locator("#sphere").focus(); await page.keyboard.press("1"); await page.locator("#pin").click();
    await page.locator('#w-list [data-conversation="'+secondId+'"]').click();
    assert.equal(await windowFor(secondId).locator("input").inputValue(),"仅属于乙的草稿");
    await windowFor(secondId).locator("[data-locate]").click();
    assert.equal(await office.locator(".plot").count(),10);
    assert.match(await windowFor(secondId).locator(".usage").innerText(),/已用 105/);
    await office.locator('[data-run="'+scope.runId+'"]').click();
    await office.locator('[data-event-id="archived-b"]').click();
    assert.equal(await office.locator(".evidence").innerText(),"仍属于乙");
    assert.equal(await page.evaluate(()=>new Set(activeConversations().map(c=>c.plot)).size),10);
    assert.deepEqual(remote,[]); assert.deepEqual(errors,[]);
    console.log("PASS independent conversations, live drafts, expanding fenced plots, mouse pan, scoped late events, usage revisions, reload, ten-chat limit and history restoration. HTTP=0.");
  } finally { await ctx.close(); }
};
