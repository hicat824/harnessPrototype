
// Each page owns one interactive content tree. Its parking place supplies a viewport
// while the page is on the sphere and has no floating window.
const pageViews = new Map();
function getPageView(id) {
  if (pageViews.has(id)) return pageViews.get(id);
  const parking = document.createElement("div");
  parking.className = "windowView";
  parking.dataset.id = id;
  parking.dataset.kind = byId[id].kind;
  parking.dataset.layout = "regular";
  const [w,h] = byId[id].size;
  parking.style.cssText = "width:"+(w-2)+"px;height:"+(h-59)+"px";
  parking.style.setProperty("--t", byId[id].t);
  const content = document.createElement("div");
  content.className = "content";
  parking.append(content);
  $("parkedViews").append(parking);
  const view = {content, parking};
  pageViews.set(id, view);
  const changed = () => invalidateThumbnail(id);
  content.addEventListener("input", changed);
  content.addEventListener("change", changed);
  content.addEventListener("scroll", changed, {capture:true, passive:true});
  view.observer = new ResizeObserver(changed);
  view.observer.observe(content);
  renderWindow(id);
  return view;
}
const scrollSelector = ".sessions,.sessionPeek,.actors,.traceEvents,.evidence,.chatLog";
function contentScrollNodes(content) {
  return [content, ...content.querySelectorAll(scrollSelector)];
}
function movePageContent(content, attach) {
  const positions = contentScrollNodes(content).map(node => [node, node.scrollLeft, node.scrollTop]);
  attach();
  for (const [node, x, y] of positions) {
    if (x || y) node.scrollTo(x, y);
  }
}

const windowsState=Object.create(null);let focusId=null;const GAP=8, margin=6;
function dims(){return {w:$("world").clientWidth,h:$("world").clientHeight}}
function overlap(a,b){return a.x<b.x+b.w+GAP-.1&&a.x+a.w+GAP>b.x+.1&&a.y<b.y+b.h+GAP-.1&&a.y+a.h+GAP>b.y+.1}
function minimum(W,H){return [Math.min(215,W-2*margin),Math.min(158,H-2*margin)]}
function findSpace(id,at,want){const W=dims().w,H=dims().h,obs=Object.entries(windowsState).filter(([k])=>k!==id).map(([,v])=>v);if(W<35||H<35)return null;const [mw,mh]=minimum(W,H);const w=bound(want[0],mw,W-2*margin),h=bound(want[1],mh,H-2*margin);
 for(const [tw,th] of [[w,h],[Math.max(mw,Math.round(w*.85)),Math.max(mh,Math.round(h*.82))],[mw,h],[w,mh],[mw,mh]]){
  const X=[at.x,margin,W-tw-margin],Y=[at.y,margin,H-th-margin];for(const b of obs){X.push(b.x-tw-GAP,b.x+b.w+GAP,b.x);Y.push(b.y-th-GAP,b.y+b.h+GAP,b.y)}
  let win=null,dist=Infinity;for(let x of X)for(let y of Y){x=bound(Math.round(x),margin,W-tw-margin);y=bound(Math.round(y),margin,H-th-margin);let a={x,y,w:tw,h:th};if(obs.some(b=>overlap(a,b)))continue;let score=(x-at.x)**2+(y-at.y)**2;if(score<dist){win=a;dist=score}}if(win)return win
 }return null
}
const SNAP_ENTER = 12;
const SNAP_RELEASE = 20;

function neighbours(id) {
  return Object.entries(windowsState).filter(([key]) => key !== id).map(([, rect]) => rect);
}

function spansOverlap(start, end, otherStart, otherEnd) {
  return start < otherEnd && end > otherStart;
}

// The collision sweep runs before magnetic alignment. A fast drag cannot skip a window.
function constrainMove(rect, wantedX, wantedY, area, others) {
  let x = bound(Math.round(wantedX), margin, area.w - rect.w - margin);
  let y = bound(Math.round(wantedY), margin, area.h - rect.h - margin);
  for (const other of others) {
    if (!spansOverlap(rect.y, rect.y + rect.h, other.y - GAP, other.y + other.h + GAP)) continue;
    if (x > rect.x && rect.x + rect.w + GAP <= other.x) x = Math.min(x, other.x - rect.w - GAP);
    if (x < rect.x && rect.x >= other.x + other.w + GAP) x = Math.max(x, other.x + other.w + GAP);
  }
  for (const other of others) {
    if (!spansOverlap(x, x + rect.w, other.x - GAP, other.x + other.w + GAP)) continue;
    if (y > rect.y && rect.y + rect.h + GAP <= other.y) y = Math.min(y, other.y - rect.h - GAP);
    if (y < rect.y && rect.y >= other.y + other.h + GAP) y = Math.max(y, other.y + other.h + GAP);
  }
  return {...rect, x, y};
}

const snapAxes = {
  x: {pos: "x", size: "w", cross: "y", crossSize: "h", start: "left", end: "right"},
  y: {pos: "y", size: "h", cross: "x", crossSize: "w", start: "top", end: "bottom"}
};
const resizeDirections = {
  n:  {y: "top", label: "上边"},
  e:  {x: "right", label: "右边"},
  s:  {y: "bottom", label: "下边"},
  w:  {x: "left", label: "左边"},
  nw: {x: "left", y: "top", label: "左上角"},
  ne: {x: "right", y: "top", label: "右上角"},
  sw: {x: "left", y: "bottom", label: "左下角"},
  se: {x: "right", y: "bottom", label: "右下角"}
};

function setExtent(rect, axis, edge, size) {
  if (edge === axis.start) rect[axis.pos] += rect[axis.size] - size;
  rect[axis.size] = size;
}

function constrainResize(rect, width, height, area, others, edges) {
  const result = {...rect};
  const [minWidth, minHeight] = minimum(area.w, area.h);
  function fitAxis(axis, edge, wanted, minSize) {
    if (!edge) return;
    const {pos, size, cross, crossSize} = axis;
    const near = result[pos], far = near + result[size];
    const fromStart = edge === axis.start;
    let maxSize = fromStart ? far - margin : area[size] - margin - near;
    for (const other of others) {
      if (!spansOverlap(result[cross], result[cross] + result[crossSize],
                        other[cross] - GAP, other[cross] + other[crossSize] + GAP)) continue;
      const before = other[pos] + other[size] + GAP, after = other[pos] - GAP;
      if (fromStart && before <= near) maxSize = Math.min(maxSize, far - before);
      if (!fromStart && after >= far) maxSize = Math.min(maxSize, after - near);
    }
    setExtent(result, axis, edge, bound(Math.round(wanted), minSize, maxSize));
  }
  // Shorten first so a corner can clear a neighbour before expanding on the other axis.
  if (height < rect.h) fitAxis(snapAxes.y, edges.y, height, minHeight);
  fitAxis(snapAxes.x, edges.x, width, minWidth);
  if (height >= rect.h) fitAxis(snapAxes.y, edges.y, height, minHeight);
  return result;
}

function nearestSnap(rect, axis, area, others, edges, previous) {
  const {pos, size, cross, crossSize, start, end} = axis;
  const near = rect[pos], far = near + rect[size];
  const from = rect[cross], to = from + rect[crossSize];
  let best = null;

  function consider(edge, target) {
    if (edges && edges[pos] !== edge) return;
    const delta = target - (edge === start ? near : far);
    const kept = previous?.edge === edge && previous.target === target;
    if (Math.abs(delta) > (kept ? SNAP_RELEASE : SNAP_ENTER)) return;
    if (!best || (kept && !best.kept) ||
        (kept === best.kept && Math.abs(delta) < Math.abs(best.delta))) {
      best = {edge, target, delta, kept};
    }
  }

  consider(start, margin);
  consider(end, area[size] - margin);
  for (const other of others) {
    const otherFrom = other[cross], otherTo = otherFrom + other[crossSize];
    if (spansOverlap(from, to, otherFrom, otherTo)) {
      // Opposing edges dock with the same gutter used by collision detection.
      consider(start, other[pos] + other[size] + GAP);
      consider(end, other[pos] - GAP);
    } else if (Math.min(Math.abs(from - otherTo - GAP), Math.abs(otherFrom - to - GAP)) <= SNAP_ENTER) {
      // Beside or above another window, its near or far edge can also line up flush.
      consider(start, other[pos]);
      consider(end, other[pos] + other[size]);
    }
  }
  return best;
}

function snapRect(free, area, others, edges, held) {
  const x = nearestSnap(free, snapAxes.x, area, others, edges, held.x);
  const y = nearestSnap(free, snapAxes.y, area, others, edges, held.y);
  const choices = [[x, y]];
  if (x && y) {
    // If a third window blocks a corner fit, retain the held or nearest single edge.
    const preferY = y.kept !== x.kept ? y.kept : Math.abs(y.delta) < Math.abs(x.delta);
    choices.push(...(preferY ? [[null, y], [x, null]] : [[x, null], [null, y]]));
  }
  const [minWidth, minHeight] = minimum(area.w, area.h);
  for (const [horizontal, vertical] of choices) {
    const next = {...free};
    for (const [axis, contact] of [[snapAxes.x, horizontal], [snapAxes.y, vertical]]) {
      if (!contact) continue;
      if (edges) {
        const delta = contact.edge === axis.start ? -contact.delta : contact.delta;
        setExtent(next, axis, contact.edge, next[axis.size] + delta);
      } else {
        next[axis.pos] += contact.delta;
      }
    }
    if (next.w < minWidth || next.h < minHeight || next.x < margin || next.y < margin ||
        next.x + next.w > area.w - margin || next.y + next.h > area.h - margin) continue;
    if (others.some(other => overlap(next, other))) continue;
    held.x = horizontal;
    held.y = vertical;
    return next;
  }
  held.x = held.y = null;
  return free;
}

function updateRect(id, first, second, edges, held) {
  const rect = windowsState[id], area = dims(), others = neighbours(id);
  const candidate = edges ? constrainResize(rect, first, second, area, others, edges)
                          : constrainMove(rect, first, second, area, others);
  const free = others.some(other => overlap(candidate, other)) ? rect : candidate;
  Object.assign(rect, held ? snapRect(free, area, others, edges, held) : free);
  applyRect(id);
}

function moveRect(id, x, y, held) {
  updateRect(id, x, y, null, held);
}

function resizeRect(id, width, height, held, edges = resizeDirections.se) {
  updateRect(id, width, height, edges, held);
}

function adjustBy(id, start, dx, dy, edges, held) {
  const rect = windowsState[id];
  if (!edges) {
    const x = start.x + dx, y = start.y + dy;
    moveRect(id, x, y, held);
    return Math.abs(x - rect.x) + Math.abs(y - rect.y) > 2;
  }
  const horizontal = edges.x ? dx : 0, vertical = edges.y ? dy : 0;
  const width = start.w + (edges.x === "left" ? -horizontal : horizontal);
  const height = start.h + (edges.y === "top" ? -vertical : vertical);
  resizeRect(id, width, height, held, edges);
  return Math.abs(width - rect.w) + Math.abs(height - rect.h) > 2;
}

function layoutOf(w,h){return w/h>=2.35?"wide":w/h<=.72?"tall":"regular"}
const layoutLabels={wide:"横长",tall:"竖长",regular:"常规"};
function applyRect(id){let el=$("w-"+id),r=windowsState[id];if(!el||!r)return;Object.assign(el.style,{left:r.x+"px",top:r.y+"px",width:r.w+"px",height:r.h+"px"});const mode=layoutOf(r.w,r.h);if(el.dataset.layout!==mode){el.dataset.layout=mode;const tag=el.querySelector(".layoutTag");if(tag)tag.textContent=layoutLabels[mode]}}
function persist() {
  if (reviewSpec) return;
  const {yaw, tilt} = camera.goal ?? camera;
  try {
    localStorage.setItem(storeKey, JSON.stringify({
      settings, windows: windowsState, activeWindowId: focusId,
      selected: previewId, selectedPageId, zoom: camera.zoom, cameraPose: {yaw, tilt}
    }));
  } catch {
    // Browsers with local storage disabled can still use the current workspace.
  }
}
let toastTimer;function say(s){$("toast").textContent=s;$("toast").classList.add("show");clearTimeout(toastTimer);toastTimer=setTimeout(()=>$("toast").classList.remove("show"),2200)}
function focusWindow(id, keyboard = false) {
  focusId = id;
  for (const el of $("layer").querySelectorAll(".win")) {
    el.classList.toggle("active", el.dataset.id === id);
  }
  if (keyboard && id) $("w-"+id)?.querySelector(".wh")?.focus({preventScroll:true});
}
function closeWindow(id, quiet = false) {
  const el = $("w-"+id);
  if (!el) return;
  const {parking, content} = getPageView(id);
  parking.dataset.layout = el.dataset.layout;
  parking.style.width = content.offsetWidth + "px";
  parking.style.height = content.offsetHeight + "px";
  movePageContent(content, () => parking.append(content));
  el.remove();
  delete windowsState[id];
  invalidateThumbnail(id);
  if (focusId === id) focusWindow(Object.keys(windowsState).at(-1) || null);
  if (!quiet) { updateInspector(); persist(); say("已收回窗口"); }
}
function ghost(r,id){let e=$("ghost");if(!r){e.hidden=true;return}e.hidden=false;Object.assign(e.style,{left:r.x+"px",top:r.y+"px",width:r.w+"px",height:r.h+"px",borderColor:byId[id].t});e.textContent="松开以悬挂窗口"}
function relative(cx,cy){const r=$("world").getBoundingClientRect();return{x:cx-r.left,y:cy-r.top}}
function placement(id, cx, cy, held = {}) {
  const {x, y} = relative(cx, cy), size = byId[id].size;
  const free = findSpace(id, {x: x - size[0] / 2, y: y - 20}, size);
  return free && snapRect(free, dims(), neighbours(id), null, held);
}
function openWindow(id,opts={}){
 if (windowsState[id]) {
   focusWindow(id, !!opts.keyboard);
   updateInspector();
   if (!opts.quiet) persist();
   return true;
 }
 const n=Object.keys(windowsState).length,{w,h}=dims(),sz=opts.size||byId[id].size;
 const preferred=[{x:w*.055,y:h*.105},{x:w*.50,y:h*.14},{x:w*.07,y:h*.55},{x:w*.52,y:h*.55}][n%4];
 const r=opts.rect||findSpace(id,opts.at||preferred,sz);if(!r){if(!opts.quiet)say("没有足够的空位，请先缩小或收回一个窗口");return false}
 windowsState[id]={...r};const p=byId[id],el=document.createElement("section");el.className="win windowView";el.id="w-"+id;el.dataset.id=id;el.dataset.kind=p.kind;el.style.setProperty("--t",p.t);el.setAttribute("aria-label",p.name+"悬挂窗口");el.innerHTML='<div class="wh" tabindex="0" role="group" aria-label="移动或缩放'+esc(p.name)+'窗口"><span class="grip">⠿</span><span class="wTitle">'+icon(p.kind,16)+esc(p.name)+'</span><button class="iconBtn" data-act="close" title="收回窗口" aria-label="收回'+esc(p.name)+'">'+icon("close",15)+'</button></div><div class="content"></div><div class="winfoot"><span>MOD / '+p.n+'</span><span class="layoutTag">常规</span></div>';$("layer").appendChild(el);applyRect(id);
 const {content} = getPageView(id);
 movePageContent(content, () => el.querySelector(".content").replaceWith(content));
 invalidateThumbnail(id);
 function activate() {
   if (focusId === id) return;
   focusWindow(id);
   persist();
 }
 el.addEventListener("pointerdown", activate);
 el.addEventListener("focusin", activate);
 el.querySelector('[data-act="close"]').onclick = () => closeWindow(id);
 const titleBar = el.querySelector(".wh");

 function attach(handle, edges) {
   handle.addEventListener("pointerdown", event => {
     if (event.button !== 0 || !event.isPrimary || (!edges && event.target.closest("button"))) return;
     event.preventDefault();
     const start = {...windowsState[id]}, pointerId = event.pointerId;
     const held = {}, area = dims(), others = neighbours(id);
     for (const [name, axis] of Object.entries(snapAxes)) {
       const contact = nearestSnap(start, axis, area, others, edges);
       if (contact?.delta === 0) held[name] = contact;
     }
     handle.setPointerCapture(pointerId);

     function drag(pointer) {
       if (pointer.pointerId !== pointerId || !windowsState[id]) return;
       // Use the grab point so many one-pixel moves can pull a window out of a snap.
       const dx = pointer.clientX - event.clientX, dy = pointer.clientY - event.clientY;
       const blocked = adjustBy(id, start, dx, dy, edges, held);
       const contacts = [held.x?.edge, held.y?.edge].filter(Boolean).join(" ");
       if (contacts) el.dataset.snap = contacts;
       else delete el.dataset.snap;
       el.classList.toggle("bump", blocked && !contacts);
     }

     function stop(pointer) {
       if (pointer.pointerId !== pointerId) return;
       handle.removeEventListener("pointermove", drag);
       handle.removeEventListener("pointerup", stop);
       handle.removeEventListener("pointercancel", stop);
       handle.removeEventListener("lostpointercapture", stop);
       delete el.dataset.snap;
       el.classList.remove("bump");
       persist();
     }
     handle.addEventListener("pointermove", drag);
     handle.addEventListener("pointerup", stop);
     handle.addEventListener("pointercancel", stop);
     handle.addEventListener("lostpointercapture", stop);
   });
   handle.addEventListener("keydown", event => {
     if (event.target !== handle) return;
     const steps = {ArrowLeft:[-10,0], ArrowRight:[10,0], ArrowUp:[0,-10], ArrowDown:[0,10]};
     const step = steps[event.key];
     if (!step) return;
     event.preventDefault();
     event.stopPropagation();
     const activeEdges = edges || (event.shiftKey ? resizeDirections.se : null);
     adjustBy(id, windowsState[id], ...step, activeEdges);
     persist();
   });
 }
 attach(titleBar, null);
 for (const [direction, edges] of Object.entries(resizeDirections)) {
   const grip = document.createElement("button");
   grip.type = "button";
   grip.className = "resize";
   grip.dataset.resize = direction;
   grip.title = "拖动" + edges.label + "调整大小";
   grip.setAttribute("aria-label", p.name + "，从" + edges.label + "调整大小");
   el.append(grip);
   attach(grip, edges);
 }
 focusWindow(id,!!opts.keyboard);if(!opts.quiet){updateInspector();persist();say("已悬挂窗口")}return true
}
function renderWindow(id){
 const view = pageViews.get(id);
 if (!view) return; // A page first seen later will render from current app state.
 const c = view.content;
 if (id === "list") renderConversationList(c);
 else if (id === "office") renderOffice(c);
 else if (byId[id]?.kind === "chat") renderChat(c, conversations.get(byId[id].owner));
 else {c.innerHTML='<div class="prefHead"><div class="descriptor">LOCAL PREFERENCES</div><h3>显示与演示</h3></div><div class="prefControls"><label class="setting">球体自动旋转<input id="setAuto" type="checkbox" '+(settings.auto?'checked':'')+'></label><label class="setting">星空密度<select id="starLevel">'+["低","标准","高"].map(x=>'<option '+(x===settings.stars?"selected":"")+'>'+x+'</option>').join("")+'</select></label><label class="setting">显示 P3 委派示例<input id="setSub" type="checkbox" '+(settings.sub?"checked":"")+'></label></div><div class="prefActions"><p class="smallnote">设置与布局仅保存在当前浏览器。对话为本次打开的示例数据。</p><button class="smallbtn" id="tidy">收回所有窗口</button></div>';
 c.querySelector("#setAuto").onchange=e=>setAutoRotation(e.target.checked);c.querySelector("#starLevel").onchange=e=>{settings.stars=e.target.value;sky();persist()};c.querySelector("#setSub").onchange=e=>{settings.sub=e.target.checked;if (!settings.sub && officeView.mode === "trace") { const owner = conversations.get(officeView.conversationId); if (owner?.runs.find(r => r.id === officeView.runId)?.parentRunId) showMap(owner.id); } renderWindow("office");saveConversations();persist()};c.querySelector("#tidy").onclick=()=>{Object.keys(windowsState).forEach(k=>closeWindow(k,true));updateInspector();persist();say("已收回所有窗口，可从球面重新悬挂")}
 }
 invalidateThumbnail(id);
}
