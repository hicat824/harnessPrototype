// The canvas and the read-only page surfaces use the same projected corners.
// Only the transform changes as the sphere turns. Content is refreshed separately.
const tileWidth = 320, tileHeight = 200;
const thumbnails = new Map();
function addThumbnail(page) {
  const face = document.createElement("div");
  face.className = "faceTile";
  face.dataset.id = page.id;
  face.style.setProperty("--t", page.t);
  face.hidden = true;
  $("faceThumbnails").append(face);
  thumbnails.set(page.id, {face, revision: 1, lastRefresh: -Infinity});
}

for (const page of Object.values(byId)) addThumbnail(page);

function invalidateThumbnail(id) {
  const item = thumbnails.get(id);
  if (item) item.revision++;
}

// Map the four corners of a rectangle to the projected quadrilateral. The
// perspective terms in the last row keep the far edge in place as the page turns.
function surfaceTransform([p, q, r, s]) {
  const ux = q[0]-r[0], uy = q[1]-r[1], vx = s[0]-r[0], vy = s[1]-r[1];
  const dx = p[0]-q[0]+r[0]-s[0], dy = p[1]-q[1]+r[1]-s[1];
  const area = ux*vy-vx*uy;
  if (Math.abs(area) < 1) return null;
  const g = (dx*vy-vx*dy)/area, h = (ux*dy-dx*uy)/area;
  const transform = [
    (q[0]*(1+g)-p[0])/tileWidth, (q[1]*(1+g)-p[1])/tileWidth, 0, g/tileWidth,
    (s[0]*(1+h)-p[0])/tileHeight,(s[1]*(1+h)-p[1])/tileHeight,0, h/tileHeight,
    0,0,1,0, p[0],p[1],0,1
  ];
  return "matrix3d("+transform.join(",")+")";
}

function positionThumbnails(projected) {
  const visible = new Set();
  for (const {t, face: corners, z} of projected) {
    if (!t.id || z <= .29) continue;
    const transform = surfaceTransform(corners);
    if (!transform) continue;
    const {face} = thumbnails.get(t.id);
    visible.add(t.id);
    face.hidden = false;
    face.style.transform = transform;
    face.style.opacity = Math.min(1, (z-.29)/.19);
    face.style.zIndex = Math.round(z*100);
  }
  for (const [id, {face}] of thumbnails) {
    if (!visible.has(id)) face.hidden = true;
  }
}

function showSelectedThumbnail(id) {
  const panel = $("previewArt");
  if (panel.dataset.id === (id || "")) return;
  panel.replaceChildren();
  panel.dataset.id = id || "";
  delete panel.dataset.revision;
}

// cloneNode copies the structure. Explicitly transfer transient control values
// and scroll positions as well, including edits that have not been submitted.
function mirrorContent(source, host, width, height, revision) {
  const viewport = document.createElement("div"), copy = source.cloneNode(true);
  viewport.className = "windowView miniature";
  viewport.dataset.id = source.parentElement.dataset.id;
  viewport.dataset.kind = source.parentElement.dataset.kind;
  viewport.dataset.layout = source.parentElement.dataset.layout;
  viewport.style.width = source.offsetWidth+"px";
  viewport.style.height = source.offsetHeight+"px";
  viewport.style.transform = "translate(-50%, -50%) scale("+
    Math.min(width/source.offsetWidth, height/source.offsetHeight)+")";
  for (const element of copy.querySelectorAll("[id]")) element.removeAttribute("id");
  const controls = source.querySelectorAll("input,select,textarea");
  copy.querySelectorAll("input,select,textarea").forEach((element, i) => {
    element.value = controls[i].value;
    if ("checked" in element) element.checked = controls[i].checked;
  });
  viewport.append(copy);
  host.replaceChildren(viewport);
  const original = contentScrollNodes(source);
  contentScrollNodes(copy).forEach((node, i) => {
    if (original[i].scrollLeft || original[i].scrollTop) node.scrollTo(original[i].scrollLeft, original[i].scrollTop);
  });
  host.dataset.revision = String(revision);
}

function refreshThumbnails(now) {
  const panel = $("previewArt");
  for (const [id, item] of thumbnails) {
    const selected = id === selectedPageId;
    if (item.face.hidden && !selected) continue;
    const faceStale = !item.face.hidden && Number(item.face.dataset.revision) !== item.revision;
    const panelStale = selected && Number(panel.dataset.revision) !== item.revision;
    if (!faceStale && !panelStale) continue;
    const openingPreview = selected && !panel.hasChildNodes();
    if (!openingPreview && now-item.lastRefresh < 80) continue;
    const {content} = getPageView(id);
    if (!content.offsetWidth || !content.offsetHeight) continue;
    if (faceStale) mirrorContent(content, item.face, tileWidth, tileHeight, item.revision);
    if (panelStale && panel.clientWidth && panel.clientHeight)
      mirrorContent(content, panel, panel.clientWidth, panel.clientHeight, item.revision);
    item.lastRefresh = now;
  }
}
new ResizeObserver(() => { delete $("previewArt").dataset.revision; }).observe($("previewArt"));
