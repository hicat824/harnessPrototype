
"use strict";
const pages=[
 {id:"list",n:"01",name:"对话列表",en:"SESSIONS",short:"SESSIONS",t:"#b7a4ff",desc:"浏览本地对话，选中一项，继续查看对应的任务记录。",size:[330,275]},
 {id:"office",n:"02",name:"Agent 工位",en:"AGENT STUDIO",short:"STUDIO",t:"#86edcf",desc:"拖动工区地图，点击围栏里的小人或电脑查看运行证据。",size:[475,350]},
 {id:"chat",n:"03",name:"任务对话",en:"CONVERSATION",short:"CHAT",t:"#f1bc83",desc:"查看任务上下文与用量，在本机试写一条演示消息。",size:[355,316]},
 {id:"settings",n:"04",name:"工作台设置",en:"PREFERENCES",short:"CONFIG",t:"#8fc3ff",desc:"调整球体自转、星空密度和工位演示，布局会保存在本机。",size:[315,283]}
];
const byId = Object.create(null);
for (const page of pages) {
  page.kind = page.id;
  if (page.kind !== "chat") byId[page.id] = page;
}
const paths={list:'M5 4h14v16H5z M8 8h8 M8 12h8 M8 16h5',office:'M3 4h18v13H3z M8 21h8 M12 17v4 M7 9l2 2-2 2 M12 13h4',chat:'M3 5h18v12H9l-5 4v-4H3z M7 9h10 M7 13h6',settings:'M3 7h7 M14 7h7 M3 17h11 M18 17h3 M10 4h4v6h-4z M14 14h4v6h-4z',pin:'M5 16v3h14v-3 M12 15V4 M7 9l5-5 5 5',close:'M6 6l12 12 M18 6L6 18',home:'M3 9V4h5 M16 4h5v5 M21 15v5h-5 M8 20H3v-5 M9 12h6 M12 9v6',pause:'M8 5v14 M16 5v14',play:'M7 4l12 8-12 8z',arrow:'M5 12h14 M13 6l6 6-6 6',check:'M4 12l5 5L20 6'};
function icon(id,size=18){return '<svg class="icon" width="'+size+'" height="'+size+'" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+paths[id]+'"/></svg>'}
const officeSvg=/*__OFFICE_SVG__*/"";
function officeArt(role) {
  return '<div class="art" data-label="'+role+'">'+officeSvg+'</div>';
}
const $=id=>document.getElementById(id), esc=s=>String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const bound=(x,lo,hi)=>Math.max(lo,Math.min(hi,x));
let previewId = "office";
let selectedPageId = null;
let settings={auto:!matchMedia("(prefers-reduced-motion: reduce)").matches,stars:"标准",sub:false};
const reviewSpec=(()=>{const m=/^(list|office|chat|settings)-(wide|tall|regular)$/.exec(new URLSearchParams(location.search).get("review")||"");return m?{id:m[1],mode:m[2]}:null})();
let storeKey="liteagent-orbit-demo-v1";let saved={};try{if(!reviewSpec)saved=JSON.parse(localStorage.getItem(storeKey)||"{}")||{}}catch{};if(saved.settings){for(const k of ["auto","sub"])if(typeof saved.settings[k]==="boolean")settings[k]=saved.settings[k];if(["低","标准","高"].includes(saved.settings.stars))settings.stars=saved.settings.stars}

