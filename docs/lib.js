const NS="http://www.w3.org/2000/svg";
function el(n,a,p){const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}
function scale(d0,d1,r0,r1,log){const f=log?Math.log:x=>x;return v=>r0+(f(v)-f(d0))/(f(d1)-f(d0))*(r1-r0)}
function frame(host,o){
  const W=o.w||440,H=o.h||300,m=Object.assign({l:46,r:14,t:10,b:38},o.m||{});
  const svg=el("svg",{viewBox:`0 0 ${W} ${H}`,role:"img","aria-label":o.label||""},host);
  const x=scale(o.x[0],o.x[1],m.l,W-m.r),y=scale(o.y[0],o.y[1],H-m.b,m.t,o.log);
  o.yt.forEach(v=>{el("line",{x1:m.l,x2:W-m.r,y1:y(v),y2:y(v),class:"grid"},svg);
    el("text",{x:m.l-7,y:y(v)+4,"text-anchor":"end",class:"tick"},svg).textContent=o.yf?o.yf(v):v});
  o.xt.forEach(v=>{el("text",{x:x(v.v!==undefined?v.v:v),y:H-m.b+16,"text-anchor":"middle",class:"tick"},svg).textContent=v.t!==undefined?v.t:v});
  el("line",{x1:m.l,x2:W-m.r,y1:H-m.b,y2:H-m.b,class:"axis"},svg);
  if(o.xl)el("text",{x:(m.l+W-m.r)/2,y:H-5,"text-anchor":"middle",class:"tick"},svg).textContent=o.xl;
  if(o.yl){const t=el("text",{transform:`translate(11,${(m.t+H-m.b)/2}) rotate(-90)`,"text-anchor":"middle",class:"tick"},svg);t.textContent=o.yl}
  return {svg,x,y,W,H,m};
}
const path=(xs,ys,x,y)=>xs.map((v,i)=>(i?"L":"M")+x(v).toFixed(1)+","+y(ys[i]).toFixed(1)).join("");
const area=(xs,lo,hi,x,y)=>path(xs,hi,x,y)+xs.slice().reverse().map((v,i)=>"L"+x(v).toFixed(1)+","+y(lo[xs.length-1-i]).toFixed(1)).join("")+"Z";
function dots(g,n,cls){const a=[];for(let i=0;i<n;i++){const c=el("circle",{r:4.5,class:cls},g);el("title",{},c);a.push(c)}return a}
function setDots(a,xs,ys,x,y,tip){a.forEach((c,i)=>{c.setAttribute("cx",x(xs[i]));c.setAttribute("cy",y(ys[i]));c.firstChild.textContent=tip(i)})}
function player(host,n,onFrame,o){
  o=o||{};const bar=document.createElement("div");bar.className="player";
  const b=document.createElement("button");b.type="button";
  const r=document.createElement("input");r.type="range";r.min=0;r.max=n-1;r.value=o.start||0;r.setAttribute("aria-label",o.aria||"frame");
  const lab=document.createElement("span");lab.className="plab";
  bar.append(b,r,lab);host.appendChild(bar);
  let i=+r.value,timer=null,hold=0;const still=matchMedia("(prefers-reduced-motion: reduce)").matches;
  const show=()=>{r.value=i;lab.textContent=onFrame(i)||""};
  const stop=()=>{clearInterval(timer);timer=null;b.textContent="Play";b.setAttribute("aria-label","Play")};
  const play=()=>{if(timer)return;if(i>=n-1)i=0;b.textContent="Pause";b.setAttribute("aria-label","Pause");
    timer=setInterval(()=>{if(hold>0){hold--;return}i++;if(o.pause&&o.pause(i))hold=o.holdFrames||18;if(i>=n-1){i=n-1;show();stop();if(!still)setTimeout(()=>{if(!timer&&vis){i=0;play()}},2600);return}show()},1000/(o.fps||12))};
  b.onclick=()=>timer?stop():play();r.oninput=()=>{stop();i=+r.value;show()};
  let vis=false;new IntersectionObserver(es=>{vis=es[0].isIntersecting;if(vis&&!still&&!timer&&!host.dataset.touched)play();if(!vis)stop()},{threshold:.4}).observe(host);
  b.addEventListener("click",()=>host.dataset.touched=1);r.addEventListener("input",()=>host.dataset.touched=1);
  stop();show();
}
