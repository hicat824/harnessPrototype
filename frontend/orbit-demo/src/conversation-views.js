function updateCreateButtons() {
  const full = activeConversations().length >= conversationLimit;
  for (const button of [$("newConversation"), pageViews.get("list")?.content.querySelector("[data-new-chat]")]) {
    if (!button) continue;
    button.disabled = full;
    button.title = full ? "已放置 10 个对话，可先将一个移出工作台" : "新建对话";
  }
}

function makeActive(c) {
  if (c.slot !== null) return true;
  const used = new Set(activeConversations().map(item => item.slot));
  if (used.size >= conversationLimit) { say("已放置 10 个对话，请先移出一个"); return false; }
  let slot = 0;
  while (used.has(slot)) slot++;
  c.slot = slot;
  if (c.plot === null) c.plot = nextPlot++;
  registerChatPage(c);
  addThumbnail(byId[chatPageId(c.id)]);
  syncSphereChats();
  sceneDirty = true;
  return true;
}

function openConversation(c, selectTile = false) {
  const wasInactive = c.slot === null;
  if (!makeActive(c)) return;
  listSelection = c.id;
  const page = chatPageId(c.id);
  renderWindow("list");
  if (officeView.mode === "map" && wasInactive) showMap(c.id);
  else if (officeView.mode === "map") renderWindow("office");
  if (selectTile) selectPage(page);
  updateCreateButtons();
  saveConversations();
  if (!openWindow(page, {keyboard:true})) {
    selectPage(page);
    say("对话已在星球上，收回其他浮窗可腾出空间");
  }
}

function createConversation() {
  if (activeConversations().length >= conversationLimit) { say("已达 10 个对话"); return; }
  const c = makeConversation(newId("conv"), "新对话 " + (conversations.size+1));
  conversations.set(c.id,c);
  openConversation(c,true);
  $("w-"+chatPageId(c.id))?.querySelector(".composer input")?.focus({preventScroll:true});
}

function removeFromWorkbench(c) {
  const id = chatPageId(c.id);
  closeWindow(id,true);
  if (selectedPageId === id) clearSelection();
  if (previewId === id) previewId = "office";
  const view = pageViews.get(id);
  view?.observer.disconnect();
  view?.parking.remove();
  pageViews.delete(id);
  thumbnails.get(id)?.face.remove();
  thumbnails.delete(id);
  delete byId[id];
  c.slot = null;
  syncSphereChats();
  sceneDirty = true;
  if (officeView.conversationId === c.id) showMap(activeConversations()[0]?.id ?? null);
  else if (officeView.mode === "map") renderWindow("office");
  renderWindow("list");
  updateCreateButtons();
  updateInspector();
  saveConversations();
  persist();
  say("已移出工作台，对话记录保留在列表中");
}

function renderConversationList(container) {
  const records = [...conversations.values()];
  const current = conversations.get(listSelection);
  container.innerHTML = '<div class="listIntro"><h3>对话列表</h3><button type="button" class="smallbtn" data-new-chat>＋ 新建对话</button><p class="smallnote">'+
    activeConversations().length+' / '+conversationLimit+' 个工区</p></div><div class="sessions"></div><aside class="sessionPeek"></aside>';
  const sessions = container.querySelector(".sessions");
  for (const c of records) {
    const button = document.createElement("button");
    button.className = "talkrow";
    button.dataset.conversation = c.id;
    button.title = c.name;
    button.setAttribute("aria-current", String(c === current));
    button.innerHTML = icon("chat",16)+'<span><b>'+esc(c.name)+'</b><small>'+
      (c.slot === null ? "对话记录" : "已在星球上")+'</small></span>';
    button.onclick = () => openConversation(c);
    sessions.append(button);
  }
  const peek = container.querySelector(".sessionPeek");
  if (current) {
    peek.innerHTML = '<strong>'+esc(current.name)+'</strong><p>'+
      esc(current.messages[0]?.[1] || "等待第一条消息")+'</p>';
    if (current.slot !== null) {
      const remove = document.createElement("button");
      remove.className = "smallbtn"; remove.textContent = "移出工作台";
      remove.onclick = () => removeFromWorkbench(current);
      peek.append(remove);
    }
  }
  container.querySelector("[data-new-chat]").onclick = createConversation;
  updateCreateButtons();
}

function usageText(c) {
  if (!c.taskId) return "待提交";
  const u = c.usage, n = value => value.toLocaleString("en-US");
  const remaining = Math.max(0,u.limit-u.confirmed-u.reserved);
  return "上限 "+n(u.limit)+" · 已用 "+n(u.confirmed)+" · 预留 "+n(u.reserved)+
    (u.unknown ? "（其中未知 "+n(u.unknown)+"）" : "")+" · 可用 "+n(remaining)+" token";
}

function refreshUsage(c) {
  const pageId = chatPageId(c.id);
  const node = pageViews.get(pageId)?.content.querySelector(".usage");
  if (node) { node.textContent = usageText(c); invalidateThumbnail(pageId); }
}

function sendDemoMessage(c, text) {
  const first = !c.taskId;
  if (first) c.taskId = newId("task");
  const run = makeRun(newId("run"),"主 Agent",[]);
  c.runs.push(run);
  c.currentRunId = run.id;
  c.messages.push(["me",text],["agent","已记入本对话的本地演示。"]);
  c.draft = "";
  const scope = {conversationId:c.id, taskId:c.taskId, runId:run.id};
  acceptRunUpdate(scope,{id:newId("event"), sequence:1, time:"本轮", title:"已接收演示消息",
    evidence:"本地演示消息："+text, evidenceId:run.id+"-message"});
  if (first) {
    c.name = [...text].slice(0,18).join("");
    const id = chatPageId(c.id);
    byId[id].name = c.name;
    const win = $("w-"+id);
    if (win) {
      win.querySelector(".wTitle").innerHTML = icon("chat",16)+esc(c.name);
      win.setAttribute("aria-label",c.name+"悬挂窗口");
      win.querySelector(".wh").setAttribute("aria-label","移动或缩放"+c.name+"窗口");
      win.querySelector('[data-act="close"]').setAttribute("aria-label","收回"+c.name);
    }
    updateInspector();
  }
  renderWindow(chatPageId(c.id));
  renderWindow("list");
  if (officeView.mode === "map" || officeView.conversationId === c.id) renderWindow("office");
  saveConversations();
}

function renderChat(container,c) {
  container.dataset.conversation = c.id;
  container.innerHTML = '<div class="chatHead"><h3>'+esc(c.name)+'</h3><div class="smallnote usage">'+
    esc(usageText(c))+'</div><div class="chatActions"><button class="smallbtn" data-locate>定位工区</button><button class="textButton" data-remove>移出工作台</button></div></div>'+
    '<div class="chatLog">'+c.messages.map(([role,text])=>'<div class="msg '+(role === "me" ? "me" : "agent")+'">'+esc(text)+'</div>').join("")+
    '</div><form class="composer"><input aria-label="对话草稿" placeholder="写一条本地演示消息…" maxlength="500"><button class="smallbtn" aria-label="发送本地演示消息">'+icon("arrow",15)+'</button></form>';
  const input = container.querySelector("input");
  input.value = c.draft;
  input.oninput = () => { c.draft = input.value; saveConversations(); };
  container.querySelector("[data-remove]").onclick = () => removeFromWorkbench(c);
  container.querySelector("[data-locate]").onclick = () => {
    showMap(c.id);
    selectPage("office");
    openWindow("office",{keyboard:true});
  };
  container.querySelector("form").onsubmit = event => {
    event.preventDefault();
    const text = input.value.trim();
    if (!text) return;
    sendDemoMessage(c,text);
    container.scrollTop = container.scrollHeight;
    const log = container.querySelector(".chatLog");
    log.scrollTop = log.scrollHeight;
    container.querySelector("input").focus({preventScroll:true});
  };
}

// Place new plots on successive rings of a square spiral. Existing coordinates stay fixed.
function plotPosition(index) {
  if (!index) return {x:0,y:0};
  const ring = Math.ceil((Math.sqrt(index+1)-1)/2), side = 2*ring;
  const offset = index - (2*ring-1)**2, step = offset%side;
  const [x,y] = [[ring,1-ring+step],[ring-1-step,ring],[-ring,ring-1-step],[1-ring+step,-ring]][Math.floor(offset/side)];
  return {x:x*237,y:y*164};
}

function showMap(id) {
  const c = conversations.get(id);
  officeView.mode = "map";
  officeView.conversationId = c?.slot != null ? c.id : null;
  officeView.runId = officeView.eventId = null;
  if (c?.slot != null) {
    const p = plotPosition(c.plot);
    officeView.x = -p.x; officeView.y = -p.y;
  }
  renderWindow("office");
  saveConversations();
}

function showTrace(c, runId) {
  const run = visibleRuns(c).find(r => r.id === runId);
  if (!run || c.slot === null) return;
  Object.assign(officeView,{mode:"trace",conversationId:c.id,runId:run.id,eventId:run.events.at(-1)?.id ?? null});
  renderWindow("office");
  saveConversations();
}

function bindMapPan(viewport) {
  const world = viewport.querySelector(".plotWorld");
  function draw() {
    world.style.transform = "translate("+officeView.x+"px,"+officeView.y+"px)";
    viewport.style.backgroundPosition = officeView.x+"px "+officeView.y+"px";
    invalidateThumbnail("office");
  }
  draw();
  let drag = null;
  viewport.onpointerdown = event => {
    if (event.button !== 0 || !event.isPrimary || event.target.closest("button,select")) return;
    event.preventDefault();
    drag = {id:event.pointerId,x:event.clientX,y:event.clientY,ox:officeView.x,oy:officeView.y};
    viewport.setPointerCapture(event.pointerId);
    viewport.classList.add("dragging");
    viewport.focus({preventScroll:true});
  };
  viewport.onpointermove = event => {
    if (!drag || drag.id !== event.pointerId) return;
    officeView.x = drag.ox + event.clientX-drag.x;
    officeView.y = drag.oy + event.clientY-drag.y;
    draw();
  };
  function end(event) {
    if (!drag || drag.id !== event.pointerId) return;
    drag = null;
    viewport.classList.remove("dragging");
    saveConversations();
  }
  viewport.onpointerup = viewport.onpointercancel = viewport.onlostpointercapture = end;
  viewport.onkeydown = event => {
    if (event.target !== viewport) return;
    const shift = {ArrowLeft:[48,0],ArrowRight:[-48,0],ArrowUp:[0,48],ArrowDown:[0,-48]}[event.key];
    if (shift) {
      event.preventDefault(); event.stopPropagation();
      officeView.x += shift[0]; officeView.y += shift[1]; draw(); saveConversations();
    }
  };
}

function renderMap(container) {
  const active = activeConversations();
  const owner = conversations.get(officeView.conversationId);
  container.innerHTML = '<div class="mapTools"><strong>工区地图</strong><label>定位 <select aria-label="定位对话工区"><option value="">选择工区</option></select></label></div>'+
    '<div class="mapViewport" tabindex="0" aria-label="拖动或使用方向键平移工区地图"><div class="plotWorld"></div></div>'+
    '<div class="mapFooter"><span>拖动空地平移 · 点电脑查看证据</span><span>'+active.length+' / '+conversationLimit+'</span></div>';
  const select = container.querySelector("select"), world = container.querySelector(".plotWorld");
  for (const c of active) {
    select.add(new Option(c.name,c.id,false,c.id === owner?.id));
    const plot = document.createElement("section");
    plot.className = "plot";
    plot.dataset.conversation = c.id;
    plot.setAttribute("aria-label",c.name+"工区");
    const point = plotPosition(c.plot);
    plot.style.left = point.x+"px"; plot.style.top = point.y+"px";
    plot.style.setProperty("--plot",byId[chatPageId(c.id)].t);
    plot.innerHTML = '<header><strong>'+esc(c.name)+'</strong><button title="打开对应对话" aria-label="打开对应对话" class="openPlotChat">'+icon("chat",13)+'</button></header><div class="plotDesks"></div>';
    plot.querySelector(".openPlotChat").onclick = () => openConversation(c);
    const desks = plot.querySelector(".plotDesks");
    const roles = visibleRuns(c).filter(r => r.id === c.currentRunId || r.parentRunId === c.currentRunId && r.parentRunId);
    for (const run of roles) {
      const desk = document.createElement("button");
      desk.className = "plotDesk";
      desk.dataset.actor = run.role;
      desk.dataset.run = run.id;
      desk.setAttribute("aria-label","查看"+c.name+" · "+run.role+"的时间线");
      desk.innerHTML = officeArt(run.role === "调查员" ? "EXPLORER" : "MAIN AGENT")+
        '<span>'+esc(run.role)+'</span>';
      desk.onclick = () => showTrace(c,run.id);
      desks.append(desk);
    }
    if (!roles.length) desks.innerHTML = '<span class="emptyPlot">等待第一条消息</span>';
    world.append(plot);
  }
  select.onchange = () => { if (select.value) showMap(select.value); };
  bindMapPan(container.querySelector(".mapViewport"));
}

function renderOffice(container) {
  const c = conversations.get(officeView.conversationId);
  const run = c && visibleRuns(c).find(r => r.id === officeView.runId);
  container.dataset.office = officeView.mode === "trace" && run ? "trace" : "map";
  if (container.dataset.office === "map") { renderMap(container); return; }
  const selected = run.events.find(e => e.id === officeView.eventId);
  container.innerHTML = '<div class="traceHead"><button class="smallbtn" data-back>‹ 工区地图</button><strong>'+esc(c.name)+
    '</strong><select aria-label="查看该对话的运行"></select></div><div class="traceEvents"></div><pre class="evidence"></pre>';
  const select = container.querySelector("select");
  for (const r of visibleRuns(c)) select.add(new Option(r.role+" · "+r.id,r.id,false,r.id === run.id));
  select.onchange = () => showTrace(c,select.value);
  container.querySelector("[data-back]").onclick = () => showMap(c.id);
  const events = container.querySelector(".traceEvents");
  for (const e of run.events) {
    const button = document.createElement("button");
    button.className = "trow";
    button.dataset.eventId = e.id;
    button.setAttribute("aria-current",String(e.id === selected?.id));
    button.innerHTML = '<span>'+esc(e.time)+'</span><b>'+esc(e.title)+'</b>';
    button.onclick = () => {
      if (officeView.conversationId !== c.id || officeView.runId !== run.id) return;
      officeView.eventId = e.id; renderWindow("office"); saveConversations();
    };
    events.append(button);
  }
  const evidence = container.querySelector(".evidence");
  evidence.dataset.run = run.id;
  evidence.dataset.evidenceId = selected?.evidenceId ?? "";
  evidence.textContent = selected?.evidence || "尚无可展示的证据";
}
