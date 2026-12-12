
/* Shared spherical geometry, also used for the editable Figma projection. */
const TAU=2*Math.PI, counts=[4,7,9,10,9,7,4], bands=[85,57,34,12,-12,-34,-57,-85].map(v=>v*Math.PI/180);
const tiles=[];counts.forEach((n,j)=>{for(let i=0;i<n;i++){let id=null;if(j===3&&i===0)id="office";if(j===2&&i===8)id="list";if(j===4&&i===1)id="settings";tiles.push({i,j,id,num:tiles.length+1,lon:i*TAU/n+([0,0,0,0,-.16,0,0][j]),lat:(bands[j]+bands[j+1])/2,dLon:TAU/n,hi:bands[j],lo:bands[j+1]})}});
// Ten independent tile positions on today's sphere. The office map has its own world coordinates.
const chatSlotPositions = [[2,1],[3,1],[3,9],[4,8],[2,7],[3,3],[3,7],[2,3],[4,3],[4,6]];
function syncSphereChats() {
  const active = new Map(activeConversations().map(c => [c.slot, chatPageId(c.id)]));
  chatSlotPositions.forEach(([band, column], slot) => {
    tiles.find(tile => tile.j === band && tile.i === column).id = active.get(slot) ?? null;
  });
}
syncSphereChats();
let camera={yaw:-.10,tilt:.11,zoom:1,goal:null},hits=[],view={},gesture=null,sceneDirty=true;
const blend=(a,b,t)=>a.map((x,i)=>Math.round(x+(b[i]-x)*t)),rgb=c=>'rgb('+c.join(',')+')';
function geometry(w,h,R,cx,cy,cam,sel){
 const sy=Math.sin(cam.yaw),co=Math.cos(cam.yaw),sp=Math.sin(cam.tilt),cp=Math.cos(cam.tilt),roll=-.12,sr=Math.sin(roll),cr=Math.cos(roll);
 function project(l,p,k=1){let x=Math.cos(p)*Math.sin(l),y=-Math.sin(p),z=Math.cos(p)*Math.cos(l);const X=x*co+z*sy,Z=z*co-x*sy,Y=y*cp-Z*sp,D=Z*cp+y*sp,fac=3.8/(3.8-D*k);return [cx+(X*cr-Y*sr)*k*R*fac,cy+(X*sr+Y*cr)*k*R*fac,D]}
 const active={office:[110,213,178],list:[159,141,221],chat:[222,170,119],settings:[113,162,213]},out=[];
 for(const t of tiles){const mid=project(t.lon,t.lat);if(mid[2]<.04)continue;
 const gap=.035,dl=t.dLon*(1-gap*1.7),lt=t.hi-(t.hi-t.lo)*gap,lb=t.lo+(t.hi-t.lo)*gap;
 function uv(u,v,rad=1){return project(t.lon+(u-.5)*dl,lt+(lb-lt)*v,rad)}
 function shape(points,fill,stroke,sw=1,close=true){return {pts:points,fill,stroke,sw,close}}
 function patch(x,y,ww,hh,fill){return shape([[x,y],[x+ww,y],[x+ww,y+hh],[x,y+hh]].map(([a,b])=>uv(a,b,1.0035)),fill)}
 const rim=[],steps=5,edge=(a,b)=>{for(let i=0;i<steps;i++){let f=i/steps;rim.push(uv(a[0]*(1-f)+b[0]*f,a[1]*(1-f)+b[1]*f))}};const bevel=.025;const C=[[bevel,0],[1-bevel,0],[1,bevel],[1,1-bevel],[1-bevel,1],[bevel,1],[0,1-bevel],[0,bevel]];C.forEach((a,i)=>edge(a,C[(i+1)%C.length]));
 const pts=rim.map(p=>[p[0],p[1]]);const d=mid[2],light=bound(.44+d*.26-(mid[0]-cx)/R*.17-(mid[1]-cy)/R*.19,0,1),on=!!t.id,ac=t.id&&(active[t.id] || byId[t.id].t.slice(1).match(/../g).map(pair=>parseInt(pair,16))),sh=[];
 const graphite=blend([7,11,19],[39,52,64],light*.82+(t.num%4)*.025);
 sh.push(shape(pts,on?rgb(blend([25,32,40],ac,.78+.14*d)):rgb(graphite),on?(sel===t.id?'#d0ffed':rgb(blend(ac,[255,255,255],.26))):rgb(blend([26,37,47],[107,131,139],light*.56)),on?1.5:1));
 if(!on && d>.2){sh.push(patch(.09,.105,.10,.018,rgb(blend(graphite,[135,154,165],.45))));if(t.num%3===0){sh.push(patch(.72,.84,.12,.018,rgb(blend(graphite,[130,147,155],.35))))}}
 const face=on ? [[.04,.055],[.96,.055],[.96,.945],[.04,.945]].map(([u,v])=>uv(u,v)) : null;
 out.push({t,mid,rim:pts,sh,z:d,face});
 }return out.sort((a,b)=>a.z-b.z)
}
const sphere=$("sphere"),ctx=sphere.getContext("2d"),stars=$("stars"),bg=stars.getContext("2d");
function setupCanvas(c,w,h){const pix=Math.min(devicePixelRatio||1,2);c.width=Math.max(1,Math.round(w*pix));c.height=Math.max(1,Math.round(h*pix));const q=c.getContext("2d");q.setTransform(pix,0,0,pix,0,0);return q}
function seed(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
function sky(){const box=$("world").getBoundingClientRect(),w=box.width,h=box.height;setupCanvas(stars,w,h);bg.clearRect(0,0,w,h);const rnd=seed(495023),mult=({低:.5,标准:1,高:1.65})[settings.stars]||1;
 for(let i=0;i<Math.floor(w*h/1280*mult);i++){const x=rnd()*w,y=rnd()*h,b=rnd(),r=(.28+b*b*.9);bg.fillStyle='rgba('+(i%7?'181,213,227':'132,241,214')+','+(.15+b*.64)+')';bg.beginPath();bg.arc(x,y,r,0,TAU);bg.fill();if(b>.982){bg.fillRect(x-3,y-.4,6,.8);bg.fillRect(x-.35,y-3,.7,6)}}
}
function sceneSize() {
  const b = sphere.getBoundingClientRect(), portrait = b.width < 740 && b.height > b.width;
  setupCanvas(sphere, b.width, b.height);
  const top = portrait ? Math.min(138,b.height*.22) : Math.min(92,b.height*.12);
  const bottom = Math.min(65,b.height*.12), room = Math.max(40,b.height-top-bottom);
  view = {w:b.width,h:b.height,cx:b.width*.5,cy:top+room*.51,
    r:Math.max(32,Math.min(b.width*(portrait?.309:.244),room*.414))};
  sceneDirty = true;
}
function strokeEllipse(cx,cy,rx,ry,rot,stroke,w=1,dash=[],start=0,end=TAU){ctx.save();ctx.strokeStyle=stroke;ctx.lineWidth=w;ctx.setLineDash(dash);ctx.beginPath();ctx.ellipse(cx,cy,rx,ry,rot,start,end);ctx.stroke();ctx.restore()}
function paint(){const {w,h,cx,cy}=view;if(!w)return;const R=view.r*camera.zoom;ctx.clearRect(0,0,w,h);
 const halo=ctx.createRadialGradient(cx,cy,R*.65,cx,cy,R*1.55);halo.addColorStop(0,'rgba(107,188,194,.135)');halo.addColorStop(.73,'rgba(93,150,166,.055)');halo.addColorStop(1,'rgba(90,170,180,0)');ctx.fillStyle=halo;ctx.fillRect(0,0,w,h);
 strokeEllipse(cx,cy,R*1.49,R*.398,-.31,'#52697780');strokeEllipse(cx,cy,R*1.56,R*.44,-.31,'#56768848',.65,[2,7]);strokeEllipse(cx,cy,R*1.14,R*1.15,-.05,'#6a808435',.7,[1,8]);
 const disk=ctx.createRadialGradient(cx-R*.32,cy-R*.45,R*.13,cx,cy,R*1.05);disk.addColorStop(0,'#364954');disk.addColorStop(.57,'#1b2c38');disk.addColorStop(.94,'#172731');disk.addColorStop(1,'#4e6b76');ctx.beginPath();ctx.arc(cx,cy,R*1.034,0,TAU);ctx.fillStyle=disk;ctx.fill();
 const flat=geometry(w,h,R,cx,cy,camera,selectedPageId);hits=[];for(const f of flat){for(const s of f.sh){ctx.beginPath();s.pts.forEach((p,i)=>i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]));if(s.close)ctx.closePath();if(s.fill){ctx.fillStyle=s.fill;ctx.fill()}if(s.stroke){ctx.strokeStyle=s.stroke;ctx.lineWidth=s.sw;ctx.stroke()}}if(f.t.id&&f.z>.26)hits.push({id:f.t.id,pts:f.rim,mid:f.mid})}
 strokeEllipse(cx,cy,R*1.49,R*.398,-.31,'#78aaa9a3',.95,[],.1,2.9);const A=2.7;const ox=R*1.49*Math.cos(A),oy=R*.398*Math.sin(A),sx=cx+ox*Math.cos(-.31)-oy*Math.sin(-.31),sy=cy+ox*Math.sin(-.31)+oy*Math.cos(-.31);ctx.fillStyle='#9dcecc';ctx.beginPath();ctx.arc(sx,sy,2,0,TAU);ctx.fill();
 positionThumbnails(flat);
}
function hit(x,y){for(let i=hits.length-1;i>=0;i--){let inside=false;const a=hits[i].pts;for(let k=0,j=a.length-1;k<a.length;j=k++){if((a[k][1]>y)!==(a[j][1]>y)&&x<(a[j][0]-a[k][0])*(y-a[k][1])/(a[j][1]-a[k][1])+a[k][0])inside=!inside}if(inside)return hits[i].id}return null}
function aim(id, immediate = false) {
  const tile = tiles.find(tile => tile.id === id);
  const turn = -tile.lon - .07 - camera.yaw;
  const yaw = camera.yaw + Math.atan2(Math.sin(turn), Math.cos(turn));
  const tilt = -tile.lat + .07;
  if (immediate) {
    camera.yaw = yaw;
    camera.tilt = tilt;
    camera.goal = null;
  } else {
    camera.goal = {yaw, tilt};
  }
  sceneDirty = true;
}
function zoom(n){camera.zoom=bound(Math.round(n*100)/100,.72,1.35);$("zoomLabel").textContent=Math.round(camera.zoom*100)+"%";sceneDirty=true}
// A full turn takes 36 seconds of visible animation time.
const AUTO_RADIANS_PER_MS = TAU / 36000;
let lastFrame = 0;

function spin(now) {
  requestAnimationFrame(spin);
  if (document.hidden) {
    lastFrame = 0;
    return;
  }
  if (now - lastFrame < 32) return;
  const elapsed = lastFrame ? Math.min(60, now - lastFrame) : 0;
  lastFrame = now;

  if (selectedPageId === null && workspaceIsIdle(now)) {
    if (camera.goal) {
      const yawDelta = camera.goal.yaw - camera.yaw;
      const tiltDelta = camera.goal.tilt - camera.tilt;
      const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
      const step = reduced ? 1 : 1 - Math.exp(-elapsed / 115);
      camera.yaw += yawDelta * step;
      camera.tilt += tiltDelta * step;
      if (Math.abs(yawDelta) + Math.abs(tiltDelta) < .002 || reduced) camera.goal = null;
      sceneDirty = true;
    } else if (settings.auto) {
      camera.yaw += elapsed * AUTO_RADIANS_PER_MS;
      sceneDirty = true;
    }
  }
  if (sceneDirty) {
    paint();
    sceneDirty = false;
  }
  refreshThumbnails(now);
}
