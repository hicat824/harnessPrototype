// Each sphere tile and plot has a stable conversation owner. Slots only determine position.
const conversationLimit = 10;
const conversationStoreKey = "liteagent-orbit-conversations-v2";
const conversations = new Map();
const accentColors = ["#f1bc83", "#9cc9ef", "#b6abd8", "#98d6b1", "#e8a6a2"];
const chatTemplate = pages.find(page => page.kind === "chat");
let listSelection = null;
let nextPlot = 0;
const officeView = {mode:"map", conversationId:null, runId:null, eventId:null, x:0, y:0};

function makeConversation(id, name) {
  return {id, name, slot:null, plot:null, taskId:null, currentRunId:null, runs:[], messages:[], draft:"",
    usage:{revision:0, limit:10000, confirmed:0, reserved:0, unknown:0}};
}

function newId(prefix) {
  return prefix + "-" + (globalThis.crypto?.randomUUID?.() ||
    (Date.now().toString(36) + "-" + Math.random().toString(36).slice(2)));
}

function makeRun(id, role, entries, parentRunId = null) {
  return {id, role, parentRunId, events:entries.map(([time, title, evidence], index) =>
    ({id:id+"-event-"+(index+1), sequence:index+1, time, title, evidence, evidenceId:id+"-ref-"+(index+1)}))};
}

function sampleConversations() {
  const httpx = makeConversation("httpx", "HTTPX 客户端复用");
  httpx.taskId = "task-httpx";
  httpx.slot = 0;
  httpx.plot = 0;
  httpx.currentRunId = "run-httpx";
  httpx.usage.confirmed = 1264;
  httpx.messages = [["me","检查两次请求是否复用了同一个 HTTPX 客户端。"],["agent","两次请求共创建一个客户端。工位中的测试事件保存了离线样例回执。"]];
  httpx.runs = [
    makeRun("run-httpx","主 Agent",[
      ["00:00","接收任务","R1 · HTTPX 客户端复用实验。"],
      ["00:01","读取 client.py","R4 · src/client.py，第 24–38 行。"],
      ["00:03","运行离线测试","R7 · pytest -q\n2 passed · exit code 0\n客户端创建次数为 1（样例回执）"],
      ["00:05","验收完成","R1 · 已保存本次实验的测试回执。"]]),
    makeRun("run-httpx-child","调查员",[
      ["00:01","收到只读调查","R5 · 父运行 run-httpx。"],
      ["00:02","读取构造位置","R4 · 读取 src/client.py。"],
      ["00:03","回传调查报告","R5 · 返回一条带版本的源码引用给主 Agent。"]], "run-httpx")
  ];
  const index = makeConversation("index", "索引刷新策略");
  index.taskId = "task-index";
  index.currentRunId = "run-index";
  index.usage.confirmed = 812;
  index.messages = [["me","资料更新后，索引如何反映最新内容？"],["agent","手册已更新到 V2。请在本对话的工区查看新版引用。"]];
  index.runs = [makeRun("run-index","主 Agent",[
    ["00:00","核对手册版本","R7 · 手册从 V1 更新为 V2。"],
    ["00:02","更新关键词索引","R6 · guide.md，V2，第 8–12 行（样例引用）。"]])];
  const recovery = makeConversation("recovery", "断线恢复实验");
  recovery.taskId = "task-recovery";
  recovery.currentRunId = "run-recovery-2";
  recovery.usage = {revision:1, limit:10000, confirmed:936, reserved:300, unknown:300};
  recovery.messages = [["me","查看上一轮的恢复过程。"],["agent","已按操作编号核对 Git 合入。原模型尝试仍有 300 token 用量未知。"]];
  recovery.runs = [
    makeRun("run-recovery-1","主 Agent",[["00:00","等待合入回执","R7 · op-merge-recovery 已登记，连接中断。"]]),
    makeRun("run-recovery-2","主 Agent",[["00:06","重启后核对","R1 · 沿用原任务和操作编号。"],["00:07","确认合入","R7 · 目标分支历史含已测提交 B（样例）。"]])];
  return [httpx, index, recovery];
}

function activeConversations() {
  return [...conversations.values()].filter(c => c.slot !== null).sort((a,b) => a.slot-b.slot);
}

function chatPageId(id) {
  if (id === "httpx") return "chat"; // Keep the original saved window and keyboard shortcut.
  return "chat-" + id;
}

function registerChatPage(c) {
  const id = chatPageId(c.id);
  byId[id] = {...chatTemplate, id, owner:c.id, name:c.name, t:accentColors[c.plot % accentColors.length],
    desc:"打开此对话的消息、草稿与任务用量。"};
}

function saveConversations() {
  if (reviewSpec) return;
  try {
    sessionStorage.setItem(conversationStoreKey, JSON.stringify({
      conversations:[...conversations.values()], nextPlot, listSelection, officeView
    }));
  } catch { /* The session remains usable in memory when storage is unavailable. */ }
}

function loadConversations() {
  let records = sampleConversations(), restored = null;
  try {
    const stored = !reviewSpec && JSON.parse(sessionStorage.getItem(conversationStoreKey) || "null");
    if (stored && Array.isArray(stored.conversations) && stored.conversations.every(c =>
      c && typeof c.id === "string" && typeof c.name === "string" && Array.isArray(c.messages) &&
      Array.isArray(c.runs) && c.usage && typeof c.draft === "string")) {
      records = stored.conversations;
      restored = stored;
    }
  } catch { /* An old session can be reopened using the local examples. */ }
  const usedSlots = new Set();
  for (const c of records) {
    if (c.slot !== null && (!Number.isInteger(c.slot) || c.slot < 0 || c.slot >= conversationLimit ||
        usedSlots.has(c.slot) || !Number.isSafeInteger(c.plot) || c.plot < 0)) c.slot = null;
    conversations.set(c.id,c);
    if (c.slot !== null) { usedSlots.add(c.slot); registerChatPage(c); }
  }
  nextPlot = Math.max(0,...records.map(c => Number.isSafeInteger(c.plot) ? c.plot+1 : 0));
  listSelection = conversations.has(restored?.listSelection) ? restored.listSelection : records[0]?.id;
  const view = restored?.officeView;
  if (view && Number.isFinite(view.x) && Number.isFinite(view.y)) {
    officeView.x = view.x;
    officeView.y = view.y;
    const c = conversations.get(view.conversationId);
    if (c && c.slot !== null) {
      officeView.conversationId = c.id;
      const run = visibleRuns(c).find(r => r.id === view.runId);
      if (run) {
        officeView.runId = run.id;
        officeView.eventId = run.events.find(e => e.id === view.eventId)?.id ?? null;
        officeView.mode = view.mode === "trace" ? "trace" : "map";
      }
    }
  }
  if (!officeView.conversationId) officeView.conversationId = activeConversations()[0]?.id ?? null;
}

function visibleRuns(c) {
  return c.runs.filter(run => !run.parentRunId || settings.sub);
}

function resolveRun(scope) {
  const c = conversations.get(scope.conversationId);
  if (!c || !c.taskId || c.taskId !== scope.taskId) return null;
  const run = c.runs.find(item => item.id === scope.runId);
  return run ? {c,run} : null;
}

// Both the sample sender and any future transport must attach the original request scope.
function acceptRunUpdate(scope, event, usage) {
  const source = resolveRun(scope);
  if (!source) return false;
  const {c,run} = source;
  let changed = false;
  if (event && !run.events.some(prior => prior.id === event.id)) {
    run.events.push(event);
    run.events.sort((a,b) => a.sequence-b.sequence);
    changed = true;
  }
  if (usage && usage.revision > c.usage.revision) {
    c.usage = {...usage};
    refreshUsage(c);
    changed = true;
  }
  if (changed) {
    if (officeView.mode === "trace" && officeView.conversationId === c.id && officeView.runId === run.id)
      renderWindow("office");
    saveConversations();
  }
  return changed;
}

loadConversations();
