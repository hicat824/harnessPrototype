const assert = require("node:assert/strict");

module.exports = async function verifyLiveThumbnails(browser, file) {
  const ctx = await browser.newContext({offline:true, reducedMotion:"reduce", serviceWorkers:"block",
    viewport:{width:1440,height:900}});
  const page = await ctx.newPage(), errors = [], requests = [];
  ctx.on("request", r => { if (/^https?:/.test(r.url())) requests.push(r.url()); });
  page.on("pageerror", e => errors.push(e.message));
  const mirror = id => '.faceTile[data-id="'+id+'"]';
  async function equals(selector, read, expected) {
    await page.waitForFunction(({selector, read, expected}) => {
      const nodes = [...document.querySelectorAll(selector)];
      return nodes.length === 2 && nodes.every(n => n[read] === expected);
    }, {selector, read, expected}, {timeout:2500});
  }
  const copies = (id, selector) => mirror(id)+" "+selector+", #previewArt "+selector;
  async function select(id, key) {
    await page.locator("#sphere").focus();
    await page.keyboard.press(key);
    await page.waitForSelector(mirror(id)+" .content");
    await page.waitForFunction(id => document.querySelector("#previewArt .miniature")?.dataset.id === id, id);
  }
  try {
    await page.goto(file);
    await page.waitForFunction(() => document.querySelectorAll(".faceTile:not([hidden]) .content").length===4);
    assert.ok(await page.locator("#inspector").isHidden());
    assert.equal(await page.locator("#dock, #modules, #wcount").count(),0);
    await page.locator("#sphere").focus();
    await page.keyboard.press("Enter");
    assert.equal(await page.locator(".win").count(),0);

    await select("chat","3");
    await page.locator("#pin").click();
    const input = page.locator("#w-chat .composer input");
    const staticPose = await page.evaluate(() => camera.yaw);
    await input.fill("离线缩略图草稿");
    await equals(copies("chat",".composer input"), "value", "离线缩略图草稿");
    await input.press("Enter");
    await page.waitForFunction(() => ["#previewArt",'.faceTile[data-id="chat"]'].every(root =>
      [...document.querySelector(root).querySelectorAll(".msg.me")].at(-1)?.textContent === "离线缩略图草稿"));
    await input.fill("收回后保留");
    await page.locator("#w-chat [data-act=close]").click();
    await equals(copies("chat",".composer input"), "value", "收回后保留");
    await page.locator("#pin").click();
    assert.equal(await input.inputValue(), "收回后保留");
    assert.equal(await page.evaluate(() => camera.yaw),staticPose);
    await page.locator("#w-chat [data-act=close]").click();

    await select("list","1");
    await page.locator("#pin").click();
    await page.locator('#w-list [data-conversation="recovery"]').click();
    await equals(copies("list",'.talkrow[aria-current=true]'), "title", "断线恢复实验");
    const recoveryInput = page.locator("#w-chat-recovery .composer input");
    await select("chat-recovery","3");
    await equals(copies("chat-recovery",".chatHead h3"),"textContent","断线恢复实验");
    await page.evaluate(() => {closeWindow("list");moveRect("chat-recovery",6,6);resizeRect("chat-recovery",1100,172);});
    await page.waitForFunction(() => ['#previewArt','.faceTile[data-id=chat-recovery]'].every(root =>
      document.querySelector(root+" .miniature")?.dataset.layout === "wide"));
    await recoveryInput.fill("变形时保留这行");
    await page.evaluate(() => resizeRect("chat-recovery",220,610));
    await page.waitForFunction(() => ['#previewArt','.faceTile[data-id=chat-recovery]'].every(root =>
      document.querySelector(root+" .miniature")?.dataset.layout === "tall"));
    await equals(copies("chat-recovery",".composer input"),"value","变形时保留这行");
    await page.locator("#w-chat-recovery [data-act=close]").click();

    await select("chat-recovery","3");
    await page.locator("#pin").click();
    for (let i=0;i<4;i++) {
      await recoveryInput.fill("滚动同步检查，第 "+i+" 条。".repeat(8));
      await recoveryInput.press("Enter");
    }
    const offset = await page.locator("#w-chat-recovery .content").evaluate(n => {
      n.scrollTop = Math.floor((n.scrollHeight-n.clientHeight)/2);
      return n.scrollTop;
    });
    assert.ok(offset>0);
    await equals(copies("chat-recovery",".content"),"scrollTop",offset);
    await page.locator("#w-chat-recovery [data-act=close]").click();
    await equals(copies("chat-recovery",".content"),"scrollTop",offset);

    await select("settings","4");
    await page.locator("#pin").click();
    await page.locator("#w-settings #starLevel").selectOption("高");
    await equals(copies("settings","select"),"value","高");
    await page.locator("#w-settings #setSub").check();
    await equals(copies("settings",".setting:last-child input"),"checked",true);
    await page.locator("#w-settings [data-act=close]").click();
    await select("office","2");
    await page.locator("#pin").click();
    const face = page.locator(mirror("office"));
    await page.waitForFunction(() => document.querySelectorAll('.faceTile[data-id="office"] .plot').length === 2);
    const before = await face.screenshot();
    await page.locator('#w-office [aria-label="定位对话工区"]').selectOption("httpx");
    await page.locator('#w-office .plot[data-conversation="httpx"] [data-actor="主 Agent"]').click();
    await page.locator('#w-office [aria-label="查看该对话的运行"]').selectOption("run-httpx-child");
    await page.locator('#w-office [data-event-id="run-httpx-child-event-3"]').click();
    await equals(copies("office",".evidence"),"textContent","R5 · 返回一条带版本的源码引用给主 Agent。");
    assert.ok(!before.equals(await face.screenshot()), "the rendered tile must visibly change with the window");
    await page.locator("#w-office [data-act=close]").click();
    assert.deepEqual(await page.evaluate(() => {
      const ids = [...document.querySelectorAll("[id]")].map(n=>n.id);
      return ids.filter((id,i)=>ids.indexOf(id)!==i);
    }), []);
    await page.keyboard.press("Escape");
    assert.ok(await page.locator("#inspector").isHidden());
    assert.equal(await page.locator("#pgdesc").textContent(),"");
    assert.equal(await page.locator("#previewArt").innerHTML(),"");
    // Reuse a visible mirror across animation frames, then update a hidden one on return.
    const stale = await page.locator(mirror("settings")).getAttribute("data-revision");
    await page.evaluate(() => { camera.yaw+=Math.PI; camera.goal=null; sceneDirty=true; });
    await page.waitForFunction(() => document.querySelector('.faceTile[data-id=settings]').hidden);
    await page.locator("#topSettings").click();
    await page.locator("#w-settings #starLevel").selectOption("低");
    assert.equal(await page.locator(mirror("settings")).getAttribute("data-revision"),stale);
    await select("settings","4");
    await equals(copies("settings","select"),"value","低");
    await page.keyboard.press("Escape");
    await page.locator("#anim").click();
    await page.waitForFunction(() => document.querySelector('.faceTile[data-id=settings] input')?.checked);
    const unchanged = await page.locator(mirror("settings")+" .content").elementHandle();
    await page.waitForTimeout(180);
    assert.ok(await unchanged.evaluate(n=>n.isConnected));
    await page.locator("#anim").click();
    await page.locator("#w-settings [data-act=close]").click();
    for (const [width,height] of [[390,780],[844,390],[320,568]]) {
      await page.setViewportSize({width,height});
      await page.goto(file);
      assert.ok(await page.locator("#inspector").isHidden());
      await select("office","2");
      assert.ok(await page.locator("#pgname").isVisible());
      const panel = await page.locator("#inspector").boundingBox();
      assert.ok(panel.x>=0 && panel.y>=0 && panel.x+panel.width<=width+1 && panel.y+panel.height<=height+1);
      const box = await page.evaluate(() => {
        const {x,y} = sphere.getBoundingClientRect();
        const p=hits.find(h=>h.id==="office").mid;
        return document.elementFromPoint(x+p[0],y+p[1]) === sphere;
      });
      assert.ok(box, "the selected face remains reachable at "+width+"×"+height);
      await page.keyboard.press("Escape");
    }
    assert.deepEqual(requests,[]);
    assert.deepEqual(errors,[]);
    console.log("PASS selection-only metadata; live projected thumbnails, drafts, messages, sessions, settings, evidence, reflow and narrow screens. HTTP=0.");
  } finally { await ctx.close(); }
};
