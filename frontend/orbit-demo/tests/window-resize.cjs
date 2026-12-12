const assert = require("node:assert/strict");

module.exports = async function verifyWindowResize(browser, file) {
  const options = {offline:true, reducedMotion:"reduce", serviceWorkers:"block"};
  const desktop = await browser.newContext({...options, viewport:{width:1280,height:900}});
  const errors = [], requests = [];
  async function openPage(context) {
    const page = await context.newPage();
    page.on("pageerror", error => errors.push(error.message));
    context.on("request", req => { if (/^https?:/.test(req.url())) requests.push(req.url()); });
    await page.goto(file);
    return page;
  }
  async function arrange(page, windows) {
    await page.evaluate(windows => {
      for (const id of Object.keys(windowsState)) closeWindow(id, true);
      for (const [id,x,y,w,h] of windows) {
        if (!openWindow(id,{at:{x,y},size:[w,h],quiet:true})) throw Error("window does not fit");
      }
    }, windows);
  }
  const rect = (page, id) => page.evaluate(id => ({...windowsState[id]}), id);
  async function pointOnBorder(page, id, direction) {
    const box = await page.locator("#w-"+id).boundingBox();
    // Exercise the visible border itself, including corner intersections.
    const x = box.x + (direction.includes("w") ? 1 : direction.includes("e") ? box.width-1 : box.width/2);
    const y = box.y + (direction.includes("n") ? 1 : direction.includes("s") ? box.height-1 : box.height/2);
    const target = await page.evaluate(([x,y]) => document.elementFromPoint(x,y)?.dataset.resize, [x,y]);
    assert.equal(target,direction,id+" / "+direction+" border");
    return {x,y};
  }
  async function grab(page, id, direction) {
    const {x,y} = await pointOnBorder(page,id,direction);
    await page.mouse.move(x,y);
    await page.mouse.down();
    return (dx,dy) => page.mouse.move(x+dx,y+dy);
  }

  try {
    const page = await openPage(desktop);
    const base = {x:400,y:280,w:330,h:250};
    for (const id of ["list","office","chat","settings"]) {
      for (const dir of ["n","s","w","e","nw","ne","sw","se"]) {
        await arrange(page, [[id,400,280,330,250]]);
        const move = await grab(page,id,dir);
        const west = dir.includes("w"), north = dir.includes("n");
        const horizontal = west || dir.includes("e"), vertical = north || dir.includes("s");
        for (const d of [46,-23]) {
          await move(west ? -d : d, north ? -d : d);
          assert.deepEqual(await rect(page,id), {
            x:base.x-(west?d:0), y:base.y-(north?d:0),
            w:base.w+(horizontal?d:0), h:base.h+(vertical?d:0)
          },id+" "+dir+" "+d);
        }
        await page.mouse.up();
      }
    }

    await arrange(page,[["list",400,280,330,250]]);
    let move = await grab(page,"list","nw");
    await move(185,170);
    assert.deepEqual(await rect(page,"list"),{x:515,y:372,w:215,h:158},"fixed corner at minimum size");
    await page.mouse.up();

    // Catch, retain and release the upper-left screen edges; leave a passive axis alone.
    await arrange(page,[["chat",40,50,330,250]]);
    move = await grab(page,"chat","nw");
    await move(-26,-35);
    assert.deepEqual(await rect(page,"chat"),{x:6,y:6,w:364,h:294});
    await page.mouse.up();
    move = await grab(page,"chat","w");
    await move(17,44);
    assert.deepEqual(await rect(page,"chat"),{x:6,y:6,w:364,h:294});
    assert.equal(await page.locator("#w-chat").getAttribute("data-snap"),"left");
    await move(23,44);
    assert.deepEqual(await rect(page,"chat"),{x:29,y:6,w:341,h:294});
    await page.mouse.up();

    const left = ["office",60,334,265,215], top = ["settings",455,52,254,180];
    await arrange(page,[["list",430,325,330,250],left,top]);
    move = await grab(page,"list","nw");
    for (const [dx,dy] of [[-88,-78],[-240,-180]]) {
      await move(dx,dy);
      assert.deepEqual(await rect(page,"list"),{x:333,y:240,w:427,h:335});
      assert.equal(await page.locator("#w-list").getAttribute("data-snap"),"left top");
    }
    await page.mouse.up();
    assert.deepEqual(await rect(page,"office"),{x:60,y:334,w:265,h:215});
    assert.deepEqual(await rect(page,"settings"),{x:455,y:52,w:254,h:180});

    // In one pointer event, retract the top edge past a neighbour while expanding left.
    await arrange(page,[["list",390,325,330,285],["office",95,240,238,158]]);
    move = await grab(page,"list","nw");
    await move(-140,100);
    await page.mouse.up();
    assert.deepEqual(await rect(page,"list"),{x:250,y:425,w:470,h:185});
    assert.ok(await page.locator("#w-list .content").evaluate(content => {
      const bounds = content.getBoundingClientRect();
      return content.contains(document.elementFromPoint(bounds.right-2, bounds.y+bounds.height/2));
    }), "the scrollbar area should remain reachable");
    const handle = page.locator("#w-list [data-resize=w]");
    await handle.focus();
    await handle.press("ArrowLeft");
    assert.deepEqual(await rect(page,"list"),{x:240,y:425,w:480,h:185});
    await page.reload();
    assert.deepEqual(await rect(page,"list"),{x:240,y:425,w:480,h:185},"restore x and y with width and height");
  } finally {
    await desktop.close();
  }

  const mobile = await browser.newContext({...options,isMobile:true,hasTouch:true,viewport:{width:390,height:780}});
  try {
    const page = await openPage(mobile);
    await arrange(page,[["chat",70,180,260,230]]);
    const win = page.locator("#w-chat"), input = win.locator(".composer input");
    await input.fill("触摸缩放草稿");
    const {x,y} = await pointOnBorder(page,"chat","nw");
    const touch = await mobile.newCDPSession(page);
    await touch.send("Input.dispatchTouchEvent",{type:"touchStart",touchPoints:[{x,y}]});
    await touch.send("Input.dispatchTouchEvent",{type:"touchMove",touchPoints:[{x:x-36,y:y-44}]});
    await touch.send("Input.dispatchTouchEvent",{type:"touchEnd",touchPoints:[]});
    assert.deepEqual(await rect(page,"chat"),{x:34,y:136,w:296,h:274});
    assert.equal(await input.inputValue(),"触摸缩放草稿");
    // Release the resize handle, then tap the empty sky with the same touch device.
    async function tap(point) {
      await touch.send("Input.dispatchTouchEvent",{type:"touchStart",touchPoints:[point]});
      await touch.send("Input.dispatchTouchEvent",{type:"touchEnd",touchPoints:[]});
    }
    const sky = await page.locator("#sphere").boundingBox();
    const blank = {x:sky.x+16,y:sky.y+18};
    assert.equal(await page.evaluate(({x,y})=>document.elementFromPoint(x,y)?.id,blank),"sphere");
    await tap(blank);
    assert.equal(await page.locator(".win.active").count(),0);
    assert.ok(await win.isVisible());
    assert.equal(await input.inputValue(),"触摸缩放草稿");
    // Native taps also verify keyboard focus can leave and re-enter the same window.
    await win.locator(".composer button").tap();
    await page.waitForFunction(()=>[...document.querySelectorAll("#w-chat .msg.me")].at(-1)?.textContent==="触摸缩放草稿",null,{timeout:1800});
    assert.equal(await win.getAttribute("class").then(value=>value.split(" ").includes("active")),true);
    await win.locator("[data-act=close]").tap();
    await win.waitFor({state:"detached",timeout:1800});
    assert.equal(await win.count(),0,"the corner hit area must leave the close button reachable");
  } finally {
    await mobile.close();
  }
  assert.deepEqual(errors,[]);
  assert.deepEqual(requests,[]);
  console.log("PASS real four-edge and four-corner resizing on all four windows, anchored shrink/grow, minimum size, snap/release, neighbour collision, keyboard, persistence and touch.");
};
