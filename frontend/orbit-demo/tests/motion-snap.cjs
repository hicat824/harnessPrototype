const assert = require("node:assert/strict");

module.exports = async function verifyMotionAndSnap(browser, file) {
  const context = await browser.newContext({
    offline: true, reducedMotion: "no-preference", serviceWorkers: "block",
    viewport: {width: 1440, height: 900}
  });
  const page = await context.newPage();
  const errors = [], network = [];
  page.on("pageerror", error => errors.push(error.message));
  context.on("request", request => { if (/^https?:/.test(request.url())) network.push(request.url()); });

  async function spinning() {
    const initial = await page.evaluate(() => camera.yaw);
    // Check the rendered result as well as the simulation angle.
    const before = await page.locator("#sphere").screenshot();
    await page.waitForFunction(yaw => camera.yaw - yaw > .045, initial, {timeout: 2500});
    const after = await page.locator("#sphere").screenshot();
    assert.ok(!before.equals(after), "the page sphere should visibly turn");
  }

  async function fixtures(windows = []) {
    await page.evaluate(windows => {
      Object.keys(windowsState).forEach(id => closeWindow(id, true));
      for (const [id, x, y, w, h] of windows) {
        if (!openWindow(id, {at: {x,y}, size: [w,h], quiet: true})) throw Error("fixture does not fit");
      }
      updateInspector();
    }, windows);
  }
  const rect = id => page.evaluate(id => ({...windowsState[id]}), id);
  async function grab(id, resizing = false) {
    const start = await rect(id);
    const box = await page.locator("#w-" + id + (resizing ? " [data-resize=se]" : " .wh")).boundingBox();
    const x = resizing ? box.x + box.width - 3 : box.x + 60;
    const y = resizing ? box.y + box.height - 3 : box.y + 15;
    await page.mouse.move(x, y);
    await page.mouse.down();
    return (first, second, steps = 1) => page.mouse.move(
      x + first - (resizing ? start.w : start.x),
      y + second - (resizing ? start.h : start.y), {steps}
    );
  }

  try {
    await page.goto(file);
    await page.mouse.move(540, 410);
    await spinning();
    await page.keyboard.press("2");
    await page.locator("#pin").click();
    await page.keyboard.press("Escape");
    await page.mouse.move(550, 415);
    await spinning();
    await page.locator("#anim").click();
    let yaw = await page.evaluate(() => camera.yaw);
    await page.waitForTimeout(320);
    assert.equal(await page.evaluate(() => camera.yaw), yaw);
    await page.reload();
    assert.equal(await page.locator("#anim").getAttribute("aria-label"), "开启自转");
    await page.locator("#topSettings").click();
    await page.waitForFunction(() => !camera.goal);
    await page.locator("#setAuto").check();
    await spinning();
    await page.mouse.move(100, 115);
    await page.mouse.down();
    assert.equal(await page.evaluate(() => !!gesture), true);
    yaw = await page.evaluate(() => camera.yaw);
    await page.waitForTimeout(320);
    assert.equal(await page.evaluate(() => camera.yaw), yaw);
    await page.mouse.up();
    await spinning();
    await page.goto(file + "?review=list-tall");
    await spinning();
    await page.emulateMedia({reducedMotion: "reduce"});
    await page.goto(file + "?review=office-regular");
    assert.equal(await page.locator("#anim").getAttribute("aria-label"), "开启自转");
    await page.locator("#anim").click();
    await spinning();

    await fixtures([["list", 150, 180, 250, 180]]);
    const area = await page.evaluate(() => dims());
    const right = area.w - 250 - 6, bottom = area.h - 180 - 6;
    let to = await grab("list");
    await to(15, 16);  // still short of both physical bounds
    assert.deepEqual(await rect("list"), {x:6, y:6, w:250, h:180});
    assert.match(await page.locator("#w-list").getAttribute("data-snap"), /left top/);
    await to(23, 121, 12);
    assert.equal((await rect("list")).x, 6);
    assert.equal((await rect("list")).y, 121);
    await to(29, 121, 6);  // fine-grained pull-away exceeds the release distance
    assert.equal((await rect("list")).x, 29);
    await to(right - 9, bottom - 7);
    assert.deepEqual(await rect("list"), {x:right, y:bottom, w:250, h:180});
    await page.mouse.up();
    assert.equal(await page.locator("#w-list").getAttribute("data-snap"), null);
    to = await grab("list");
    await to(right - 17, bottom - 16);  // re-grabbing a docked window retains its two contacts
    assert.deepEqual(await rect("list"), {x:right, y:bottom, w:250, h:180});
    await to(right - 23, bottom - 24);
    assert.deepEqual(await rect("list"), {x:right - 23, y:bottom - 24, w:250, h:180});
    await page.mouse.up();

    const peer = ["office", 650, 280, 300, 210];
    const sides = [
      {from:[110,295], near:[383,289], at:[392,280]},  // right edge and parallel top edges
      {from:[1110,340],near:[967,340], at:[958,340]},
      {from:[685,10], near:[685,84], at:[685,92]},
      {from:[685,600],near:[685,507],at:[685,498]}
    ];
    for (const item of sides) {
      await fixtures([["list", ...item.from, 250, 180], peer]);
      to = await grab("list");
      await to(...item.near);
      const actual = await rect("list");
      assert.deepEqual([actual.x, actual.y], item.at);
      assert.deepEqual(await rect("office"), {x:650,y:280,w:300,h:210});
      assert.equal(await page.evaluate(() => overlap(windowsState.list, windowsState.office)), false);
      await page.mouse.up();
    }

    // A distant window on another row provides no docking or alignment target.
    await fixtures([["list",100,10,250,180], peer]);
    to = await grab("list");
    await to(383,10);
    assert.equal((await rect("list")).x,383);
    await page.mouse.up();

    // A corner resize can dock to two different neighbours in the same gesture.
    await fixtures([["list",120,100,250,180], ["office",560,100,290,175], ["chat",120,475,300,190]]);
    to = await grab("list", true);
    await to(423,357);
    assert.deepEqual(await rect("list"),{x:120,y:100,w:432,h:367});
    await to(406,339,14);
    assert.deepEqual(await rect("list"),{x:120,y:100,w:406,h:339});
    await page.mouse.up();

    // The ghost must show the coordinates that will be committed on release.
    await fixtures();
    await page.keyboard.press("1");
    await page.keyboard.press("Escape");
    await page.waitForFunction(() => hits.some(f=>f.id==="list" && Math.abs(f.mid[0]-view.cx)<view.r*.25));
    const origin = await page.evaluate(() => {
      const rect = sphere.getBoundingClientRect(), face = hits.find(f => f.id === "list");
      return [rect.x+face.mid[0], rect.y+face.mid[1]];
    });
    const world = await page.locator("#world").boundingBox();
    await page.mouse.move(...origin);
    await page.mouse.down();
    await page.mouse.move(world.x + 165 + 15, world.y + 20 + 14, {steps:12});
    const ghost = await page.locator("#ghost").boundingBox();
    assert.deepEqual([ghost.x - world.x, ghost.y - world.y],[6,6]);
    await page.mouse.up();
    assert.deepEqual(await rect("list"),{x:6,y:6,w:330,h:275});
    assert.equal(await page.locator('#inspector:not([hidden])').count(), 0);
    await spinning();  // Dragging a page out of a freely rotating sphere is a temporary gesture.

    // An old saved preview angle is not an explicit selection in the new format.
    await page.emulateMedia({reducedMotion: "no-preference"});
    await page.goto(file);
    await page.evaluate(() => localStorage.setItem(storeKey, JSON.stringify({
      selected: "office", settings: {auto: true}, previewPose: {yaw: -.10, tilt: .11}
    })));
    await page.reload();
    await spinning();
    const pose = () => page.evaluate(() => [camera.yaw, camera.tilt]);
    async function stillWhileHeld(expected) {
      await page.waitForTimeout(220);
      assert.deepEqual(await pose(), expected, "the view should remain stable during an active operation");
    }
    const office = await page.evaluate(() => {
      const face = hits.find(face => face.id === "office"), box = sphere.getBoundingClientRect();
      return {x: box.left + face.mid[0], y: box.top + face.mid[1]};
    });
    const selectedTabs = page.locator('#inspector:not([hidden])');
    await page.mouse.move(office.x, office.y);
    await page.mouse.down();
    const pickedPose = await pose();
    await stillWhileHeld(pickedPose);
    await page.mouse.up();
    await stillWhileHeld(pickedPose);
    await page.mouse.move(1402, 75);
    await stillWhileHeld(pickedPose);
    assert.equal(await selectedTabs.getAttribute("data-id"), "office");
    assert.match(await page.locator("#orbitHint").innerText(), /Esc/);
    await page.reload();
    await stillWhileHeld(pickedPose);
    assert.equal(await selectedTabs.getAttribute("data-id"), "office");

    // Press, move and resize are independent of an existing selection hold.
    await page.locator("#pin").click();
    await page.locator("#topSettings").click();
    assert.equal(await page.locator("#setAuto").isChecked(), true);
    assert.equal(await page.locator("#pgname").innerText(), "Agent 工位");
    const startWindow = await rect("office");
    to = await grab("office");
    await to(startWindow.x + 60, startWindow.y + 30, 8);
    await stillWhileHeld(pickedPose);
    await page.mouse.up();
    await stillWhileHeld(pickedPose);
    to = await grab("office",true);
    await to(startWindow.w + 30, startWindow.h + 18, 6);
    await stillWhileHeld(pickedPose);
    await page.mouse.up();
    await stillWhileHeld(pickedPose);

    const sky = await page.evaluate(() => {
      const box = sphere.getBoundingClientRect();
      const x = box.left + 18, y = box.top + 20;
      if (document.elementFromPoint(x,y) !== sphere || hit(18,20)) throw Error("expected blank sky");
      return {x,y};
    });
    // Dragging empty sky changes the view but does not count as clicking to deselect.
    await page.mouse.move(sky.x,sky.y);
    await page.mouse.down();
    await page.mouse.move(sky.x+36,sky.y+14,{steps:6});
    await page.mouse.up();
    assert.equal(await selectedTabs.getAttribute("data-id"), "office");
    await stillWhileHeld(await pose());
    await page.mouse.click(sky.x,sky.y);
    assert.equal(await selectedTabs.count(),0);
    assert.equal(await page.locator("#pgname").textContent(),"");
    await spinning();

    // With no selection, releasing a move or a resize is enough to restart rotation.
    for (const resize of [false,true]) {
      const before = await rect("office");
      to = await grab("office",resize);
      const heldPose = await pose();
      await to((resize ? before.w : before.x)+8,(resize ? before.h : before.y)+3);
      await stillWhileHeld(heldPose);
      await page.mouse.up();
      await spinning();
    }

    await page.mouse.move(sky.x, sky.y);
    const initialZoom = await page.locator("#zoomLabel").innerText();
    await page.mouse.wheel(0, 60);
    await page.waitForFunction(label => $("zoomLabel").textContent !== label, initialZoom);
    const wheelPose = await pose();
    for (let i = 0; i < 3; i++) {
      await page.waitForTimeout(35);
      await page.mouse.wheel(0, 60);
      assert.deepEqual(await pose(),wheelPose);
    }
    await spinning();

    await page.locator("#sphere").focus();
    await page.keyboard.press("1");
    assert.equal(await selectedTabs.getAttribute("data-id"),"list");
    await stillWhileHeld(await pose());
    await page.keyboard.press("3");
    assert.equal(await selectedTabs.getAttribute("data-id"),"chat");
    const chatPose = await pose();
    await stillWhileHeld(chatPose);
    await page.locator("#help").click();
    await page.keyboard.press("Escape");
    assert.equal(await page.locator("#manual").isVisible(), false);
    assert.equal(await selectedTabs.getAttribute("data-id"),"chat");
    await stillWhileHeld(chatPose);
    // Escape clears the selection, but the ongoing title-bar drag still owns the view.
    await grab("office");
    await page.keyboard.press("Escape");
    assert.equal(await selectedTabs.count(),0);
    await stillWhileHeld(chatPose);
    await page.mouse.up();
    await spinning();
    await page.reload();
    assert.equal(await page.locator("#pgname").textContent(),"");
    assert.equal(await selectedTabs.count(),0);
    await spinning();

    // Deselecting must also respect a deliberate, persistent opt-out.
    await page.locator("#anim").click();
    await page.locator("#sphere").focus();
    await page.keyboard.press("1");
    await page.keyboard.press("Escape");
    assert.equal(await selectedTabs.count(),0);
    await stillWhileHeld(await pose());
    assert.equal(await page.locator("#setAuto").isChecked(), false);
    // A floating window can be selected independently of a page on the sphere.
    await fixtures();
    const activeWindows = page.locator(".win.active");
    const settingsWindow = page.locator("#w-settings");
    await page.locator("#topSettings").click();
    assert.ok(await page.locator("#inspector").isHidden());
    const settingsRect = await rect("settings");
    const activeBorder = await settingsWindow.evaluate(n => getComputedStyle(n).borderColor);
    for (const action of ["Escape", "blank"]) {
      await settingsWindow.locator(".wh").click({position:{x:64,y:16}});
      assert.equal(await activeWindows.getAttribute("id"),"w-settings");
      if (action === "Escape") await page.keyboard.press("Escape");
      else await page.mouse.click(sky.x,sky.y);
      assert.equal(await activeWindows.count(),0,action+" must release a floating-only selection");
      assert.equal(await page.evaluate(() => document.activeElement.closest(".win")?.id || null),null);
      assert.notEqual(await settingsWindow.evaluate(n => getComputedStyle(n).borderColor),activeBorder);
      assert.deepEqual(await rect("settings"),settingsRect);
    }

    // When both a preview and a text field are active a single dismissal clears both.
    const draft = page.locator("#w-chat .composer input");
    for (const action of ["blank", "Escape"]) {
      await page.locator("#sphere").focus();
      await page.keyboard.press("3");
      await page.locator("#pin").click();
      await draft.fill("取消选中，保留这段草稿");
      assert.equal(await activeWindows.getAttribute("id"),"w-chat");
      assert.ok(await page.locator("#inspector").isVisible());
      if (action === "Escape") await page.keyboard.press("Escape");
      else await page.mouse.click(sky.x,sky.y);
      assert.equal(await activeWindows.count(),0);
      assert.ok(await page.locator("#inspector").isHidden());
      assert.equal(await draft.inputValue(),"取消选中，保留这段草稿");
      assert.equal(await page.evaluate(() => document.activeElement.id),"sphere");
      assert.equal(await page.locator(".win").count(),2);
    }
    await page.reload();
    assert.equal(await activeWindows.count(),0,"restoring open windows should preserve deselection");
    assert.deepEqual(await rect("settings"),settingsRect);
    await settingsWindow.locator(".wh").focus();
    await page.keyboard.press("Tab");
    assert.equal(await activeWindows.getAttribute("id"),"w-settings");
    await page.reload();
    assert.equal(await activeWindows.getAttribute("id"),"w-settings");
    await page.keyboard.press("Escape");
    await page.setViewportSize({width:320,height:310});
    await page.waitForFunction(() => document.querySelectorAll(".win").length === 1);
    assert.equal(await activeWindows.count(),0,"a viewport change must not reselect a different window");
    assert.equal(await page.evaluate(() => focusId),null);
    assert.deepEqual(errors,[]);
    assert.deepEqual(network,[]);
    console.log("PASS floating-window deselection, focus release, draft and layout retention, autorotation, persistent selection, blank sky and Escape deselection, combined input holds, legacy previews, wheel and keyboard, floating windows, manual control, four-edge docking, neighbour gutters, pull-away, resize and drop preview.");
  } finally {
    await context.close();
  }
};
