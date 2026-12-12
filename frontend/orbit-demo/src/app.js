function updateInspector() {
  const id = selectedPageId, panel = $("inspector");
  const page = byId[id];
  panel.hidden = !page;
  if (page) {
    panel.dataset.id = id;
    panel.style.setProperty("--t", page.t);
    $("pgname").textContent = page.name;
    $("pgdesc").textContent = page.desc;
    $("pin").innerHTML = windowsState[id] ? icon("check", 16) + "定位窗口" : icon("pin", 16) + "悬挂窗口";
  } else {
    delete panel.dataset.id;
    $("pgname").textContent = $("pgdesc").textContent = $("pin").textContent = "";
  }
  showSelectedThumbnail(id);
  const hint = page ? "点球面空白处或按 Esc 取消选中。" : "选择页面预览，拖出页面以悬挂窗口。";
  if ($("orbitHint").textContent !== hint) $("orbitHint").textContent = hint;
}

const workspaceIsIdle = watchWorkspaceInput();

function watchWorkspaceInput() {
  const pointers = new Map();
  const keys = new Set();
  const wheelQuietMs = 150;
  let scrollUntil = 0;

  window.addEventListener("pointerdown", event => pointers.set(event.pointerId, event.target), true);
  window.addEventListener("gotpointercapture", event => {
    if (pointers.has(event.pointerId)) pointers.set(event.pointerId, event.target);
  }, true);
  const release = event => pointers.delete(event.pointerId);
  window.addEventListener("pointerup", release, true);
  window.addEventListener("pointercancel", release, true);
  window.addEventListener("lostpointercapture", event => {
    if (event.buttons === 0) release(event);
  }, true);
  window.addEventListener("pointermove", event => {
    // Recover if a mouse was released outside the browser.
    if (event.buttons === 0 && pointers.delete(event.pointerId) && gesture?.ptr === event.pointerId) {
      gesture = null;
      ghost(null);
    }
  }, true);

  window.addEventListener("keydown", event => keys.add(event.code || event.key), true);
  window.addEventListener("keyup", event => keys.delete(event.code || event.key), true);
  const scrolling = event => {
    if (event.target.closest?.("#faceThumbnails,#previewArt,#parkedViews")) return;
    scrollUntil = performance.now() + wheelQuietMs;
  };
  document.addEventListener("wheel", scrolling, {passive: true, capture: true});
  document.addEventListener("scroll", scrolling, {passive: true, capture: true});

  function resetInput() {
    for (const [pointerId, target] of pointers) {
      if (target.hasPointerCapture?.(pointerId)) target.releasePointerCapture(pointerId);
    }
    pointers.clear();
    keys.clear();
    scrollUntil = 0;
    gesture = null;
    ghost(null);
  }
  window.addEventListener("blur", resetInput);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) resetInput();
  });
  return now => pointers.size === 0 && keys.size === 0 && now >= scrollUntil;
}

function selectPage(id, center = true) {
  if (!byId[id]) return;
  selectedPageId = id;
  camera.goal = null;
  if (center) aim(id, true);
  previewId = id;
  sceneDirty = true;
  updateInspector();
  persist();
}

function clearSelection() {
  const focusedControl = document.activeElement?.closest(".win, #inspector");
  if (selectedPageId === null && focusId === null && !focusedControl) return false;

  selectedPageId = null;
  focusWindow(null);
  if (focusedControl) sphere.focus({preventScroll:true});
  sceneDirty = true;
  updateInspector();
  persist();
  return true;
}

function setAutoRotation(enabled) {
  settings.auto = enabled;
  camera.goal = null;
  syncAuto();
  persist();
}

function syncAuto() {
  const button = $("anim");
  button.innerHTML = icon(settings.auto ? "pause" : "play", 13);
  button.title = settings.auto ? "暂停自转" : "开启自转";
  button.setAttribute("aria-label", button.title);
  const checkbox = $("setAuto");
  if (checkbox) {
    checkbox.checked = settings.auto;
    invalidateThumbnail("settings");
  }
}
$("pin").onclick = () => { if (selectedPageId) openWindow(selectedPageId, {keyboard: true}); };
$("topSettings").innerHTML = icon("settings", 18);
$("topSettings").onclick = () => openWindow("settings", {keyboard: true});
$("help").onclick = () => $("manual").showModal();
$("anim").onclick = () => setAutoRotation(!settings.auto);
$("home").innerHTML=icon("home",15);$("home").onclick=()=>{zoom(1);aim(previewId, selectedPageId !== null);persist()};$("zoomIn").onclick=()=>{zoom(camera.zoom+.1);persist()};$("zoomOut").onclick=()=>{zoom(camera.zoom-.1);persist()};
function attachSurface(target) {
  target.addEventListener("pointerdown", event => {
    if (event.button !== 0 || !event.isPrimary || gesture) return;
    event.preventDefault();
    const box = sphere.getBoundingClientRect();
    const x = event.clientX, y = event.clientY;
    camera.goal = null;
    gesture = {
      id: hit(x - box.left, y - box.top), ptr: event.pointerId,
      x, y, lastX: x, lastY: y, moved: false, rect: null, ok: false, snap: {}
    };
    target.setPointerCapture(event.pointerId);
  });
  target.addEventListener("pointermove", event => {
    const g = gesture;
    const x = event.clientX, y = event.clientY;
    if (!g || g.ptr !== event.pointerId || !target.hasPointerCapture(event.pointerId)) {
      if (target === sphere) {
        const box = sphere.getBoundingClientRect();
        sphere.style.cursor = hit(x - box.left, y - box.top) ? "pointer" : "grab";
      }
      return;
    }
    if (!g.moved && Math.hypot(x - g.x, y - g.y) > 7) {
      g.moved = true;
    }
    if (g.moved && g.id) {
      const area = $("world").getBoundingClientRect();
      g.ok = x >= area.left && x <= area.right && y >= area.top && y <= area.bottom;
      g.rect = g.ok && !windowsState[g.id] ? placement(g.id, x, y, g.snap) : null;
      ghost(g.rect, g.id);
    } else if (g.moved) {
      camera.yaw += (x - g.lastX) * .006;
      camera.tilt = bound(camera.tilt - (y - g.lastY) * .005, -1.25, 1.25);
      sceneDirty = true;
    }
    g.lastX = x;
    g.lastY = y;
  });

  function finish(event, cancelled) {
    const g = gesture;
    if (!g || g.ptr !== event.pointerId) return;
    gesture = null;
    ghost(null);
    if (cancelled) return;
    if (g.id && !g.moved) {
      selectPage(g.id, false);
    } else if (g.id && g.ok) {
      if (windowsState[g.id]) openWindow(g.id);
      else if (g.rect) openWindow(g.id, {rect: g.rect});
      else say("没有足够的空位，请先缩小或收回一个窗口");
    } else if (!g.id) {
      if (g.moved) persist();
      else clearSelection();
    }
  }
  target.addEventListener("pointerup", event => finish(event, false));
  target.addEventListener("pointercancel", event => finish(event, true));
  target.addEventListener("lostpointercapture", event => finish(event, true));
}
attachSurface(sphere);
sphere.addEventListener("wheel",e=>{e.preventDefault();zoom(camera.zoom-Math.sign(e.deltaY)*.045);persist()},{passive:false});
document.addEventListener("keydown", event => {
  if ($("manual").open || $("ratioGuide").open || event.isComposing || event.defaultPrevented) return;
  if (event.key === "Escape" && clearSelection()) {
    event.preventDefault();
    return;
  }
  if (["TEXTAREA", "INPUT", "SELECT"].includes(event.target.tagName) ||
      event.ctrlKey || event.metaKey || event.altKey) return;

  if (event.key >= "1" && event.key <= "4") {
    const slot = pages[Number(event.key) - 1];
    const chat = conversations.get(listSelection);
    const id = slot.kind === "chat" ? chatPageId((chat?.slot != null ? chat : activeConversations()[0])?.id) : slot.id;
    if (byId[id]) selectPage(id);
  } else if (event.key === "+" || event.key === "=" || event.key === "-") {
    zoom(camera.zoom + (event.key === "-" ? -.1 : .1));
    persist();
  } else if (event.target === sphere || event.target === document.body) {
    const turn = {ArrowLeft: [-.12, 0], ArrowRight: [.12, 0], ArrowUp: [0, .1], ArrowDown: [0, -.1]}[event.key];
    if (turn) {
      camera.goal = null;
      camera.yaw += turn[0];
      camera.tilt = bound(camera.tilt + turn[1], -1.25, 1.25);
      sceneDirty = true;
      persist();
      event.preventDefault();
    } else if (event.key === "Enter" && selectedPageId) {
      openWindow(selectedPageId, {keyboard: true});
      event.preventDefault();
    }
  }
});
let resizeTimer;
function reflow() {
  sky();
  sceneSize();
  const before = Object.entries(windowsState), active = focusId;
  for (const [id] of before) delete windowsState[id];
  let lost = 0;
  for (const [id, rect] of before) {
    const fit = findSpace(id, rect, [rect.w, rect.h]);
    if (fit) {
      windowsState[id] = fit;
      applyRect(id);
    } else {
      closeWindow(id, true);
      lost++;
    }
  }
  if (lost) {
    const fallback = Object.keys(windowsState).at(-1) || null;
    focusWindow(active && !windowsState[active] ? fallback : active);
    say("空间变小，已收回 " + lost + " 个窗口");
  }
  updateInspector();
  persist();
}
window.addEventListener("resize",()=>{clearTimeout(resizeTimer);resizeTimer=setTimeout(reflow,80)});if (byId[saved.selected]) {
  previewId = saved.selected;
  if (saved.selectedPageId === previewId) selectedPageId = previewId;
}
if(typeof saved.zoom==="number"&&Number.isFinite(saved.zoom))zoom(saved.zoom);const initial={...saved.windows};sky();sceneSize();for(const [k,a] of Object.entries(initial)){if(byId[k]&&a&&[a.x,a.y,a.w,a.h].every(Number.isFinite))openWindow(k,{at:a,size:[a.w,a.h],quiet:true})}
// Older layouts only recorded which windows were open.
if (Object.hasOwn(saved, "activeWindowId")) {
  const id = saved.activeWindowId;
  focusWindow(typeof id === "string" && windowsState[id] ? id : null);
}
// Old demos stored a preview angle and also used its presence to pause rotation.
const savedPose = saved.cameraPose ?? saved.previewPose;
if (byId[saved.selected] && Number.isFinite(savedPose?.yaw) && Number.isFinite(savedPose?.tilt)) {
  camera.yaw = savedPose.yaw;
  camera.tilt = bound(savedPose.tilt, -1.25, 1.25);
} else if (previewId !== "office") {
  aim(previewId, true);
}
syncAuto();updateInspector();paint();requestAnimationFrame(spin);


$("newConversation").onclick = createConversation;
updateCreateButtons();
$("review").onclick=()=>$("ratioGuide").showModal();
$("ratioChoices").innerHTML=pages.map(p=>'<div class="ratioRow"><span style="--t:'+p.t+'">'+icon(p.id,16)+p.name+'</span>'+["regular","wide","tall"].map(mode=>'<a href="?review='+p.id+'-'+mode+'" target="_blank" rel="noopener" aria-label="'+p.name+' · '+layoutLabels[mode]+'">'+layoutLabels[mode]+' ↗</a>').join("")+'</div>').join("");
if(reviewSpec){const {id,mode}=reviewSpec,D=dims(),size=mode==="wide"?[Math.min(1110,D.w-18),164]:mode==="tall"?[220,Math.min(690,D.h-18)]:byId[id].size;openWindow(id,{size,at:{x:Math.max(margin,(D.w-size[0])/2),y:Math.max(margin,(D.h-size[1])/2)},quiet:true});updateInspector();const a=windowsState[id];if(!a||layoutOf(a.w,a.h)!==mode)say("当前屏幕空间有限，已适配实际比例");}
