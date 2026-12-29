'use strict';
const $ = id => document.getElementById(id);
const icon = name => '<svg class="ico" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linejoin="round" stroke-linecap="round">'+shapes[name]+'</svg>';
document.querySelectorAll('[data-icon]').forEach(el=>el.outerHTML=icon(el.dataset.icon));
const splitNames={test:'Main test',stress:'Stress test',extra:'Extra test',validation:'Validation'};
const fmt=(v,d=1)=>Number(v).toFixed(d);
const pad=n=>String(n).padStart(2,'0');
const clock=t=>pad(Math.floor(t/3600))+':'+pad(Math.floor(t%3600/60))+':'+pad(Math.floor(t%60));
const pct=(n,d)=>d?fmt(n*100/d)+'%':'—';
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const opt=(v,s,current)=>`<option value="${esc(v)}" ${String(v)===String(current)?'selected':''}>${esc(s)}</option>`;
function selector(id,label,options,style='',leading=''){
 return `<div class="select ${style}">${leading?icon(leading).replace('class="ico"','class="ico lead"'):''}<select aria-label="${label}" id="${id}">${options}</select>${icon('chevron-down')}</div>`;
}
function action(key,image,title,cls='btn-icon'){return `<button type="button" class="${cls}" title="${title}" aria-label="${title}" data-action="${key}">${icon(image)}</button>`}
function link(key,t){return `<button class="link" data-action="${key}">${t}${icon('chevron-right')}</button>`}
function pill(cls,t,img){return `<span class="pill ${cls}">${img?icon(img):''}${t}</span>`}
function metric(title,image,color,value,detail,extra='',tone=''){
 return `<article class="metric card"><div class="metric-name"><span class="icon ${color}">${icon(image)}</span>${title}</div><div class="stat"><div class="value ${tone}">${value}</div>${extra}</div><div class="metric-sub">${detail}</div></article>`
}
function spark(values,color='#2865ec'){
 const lo=Math.min(...values),span=Math.max(...values)-lo||1;
 const coords=values.map((v,j)=>fmt(115*j/Math.max(values.length-1,1),2)+','+fmt(32-(v-lo)*27/span,2));
 return `<svg aria-hidden="true" class="spark" viewBox="-2 0 120 38" preserveAspectRatio="none"><path d="M0,37 L${coords.join(' L')} L115,37 Z" fill="${color}" opacity=".065"/><polyline points="${coords.join(' ')}" stroke="${color}" stroke-linejoin="round" fill="none" stroke-width="1.8" stroke-linecap="round" vector-effect="non-scaling-stroke"/></svg>`;
}
let data,run,episodes=[],index=0,speed=1,view='monitor',scope='all',filter='all',split='test',timer=null,toastTimer,plotSize,chartWatch;
const main=$('main'),modal=$('modal');
const cur=()=>run.windows[index];
const elapsed=w=>w.start-run.windows[0].start;
const dateOf=r=>new Date(r.date+'T12:00:00').toLocaleDateString('en-GB',{day:'numeric',month:'short',year:'numeric'});
function detectEpisodes(r){
 const groups=[];let active=null;
 for(const w of r.windows){
  if(w.restart||!w.warning)active=null;
  if(!w.warning)continue;
  if(!active){active={first:w,last:w,peak:w,confirmation:null};groups.push(active)}
  active.last=w;
  if(w.confirmed&&!active.confirmation)active.confirmation=w;
  if(w.score>active.peak.score)active.peak=w;
 }
 return groups;
}
function choose(id,n){
 run=data.runs.find(r=>r.id===id)||data.runs[0];episodes=detectEpisodes(run);
 index=Math.min(run.windows.length-1,Math.max(0,(n||1)-1));scope='all';filter='all';
}
function runMenu(){
 return selector('run','Recorded experiment',Object.entries(splitNames).map(([s,l])=>`<optgroup label="${l}">${data.runs.filter(r=>r.split===s).map(r=>opt(r.id,r.name,run.id)).join('')}</optgroup>`).join(''),'run','database');
}
function heading(title){
 let performance=view==='performance';
 return `<div class="title"><div class="tgroup"><h1>${title}</h1>${performance?'':`<span class="tag">${icon('history')}Run replay</span>`}</div>
 <div class="inline">${performance?selector('split','Evaluation set',Object.entries(splitNames).map(([k,v])=>opt(k,v,split)).join(''),'','database'):runMenu()}
 <button data-action="export" class="btn primary" aria-label="Export CSV" title="Export CSV">${icon('download')}<span class="export-word">Export CSV</span></button></div></div>`
}
function footerText(){
 const txt=view==='performance'?'ASHRAE RP-1043  ·  Recorded laboratory data':`${splitNames[run.split]} &nbsp; / &nbsp; ${esc(run.id)} &nbsp; · &nbsp; ${dateOf(run)} &nbsp; · &nbsp; 24 readings per window`;
 return `<footer class="footnote"><span>${txt}</span>${link('help','How detection works')}</footer>`;
}
function monitor(){
 return heading('Chiller monitor')+`<section id="metrics" class="metrics" aria-label="Current window"></section>
 <div id="trend-note" class="trend-note" hidden>Experimental warning · Recent scores stayed high and thermal readings agreed. The original detector is clear for this window.</div>
 <section class="card diagnosis" id="diagnosis" aria-label="Fault diagnosis"></section>
 <div class="grid"><section class="card chart-card" aria-label="Score chart">
 <div class="row chart-top"><h2>Anomaly score</h2><div class="inline">${selector('range','Chart time range',[['all','Full run'],['3','3 hours'],['1','1 hour']].map(([k,v])=>opt(k,v,scope)).join(''),'compact')}${action('expand','maximize-2','Expand chart')}</div></div>
 <div class="legends"><span><i class="legend"></i>Model score</span><span><i class="legend th"></i>Threshold ${fmt(data.threshold,3)}</span><span><i class="legend mark"></i>Selected window</span></div>
 <div class="plot" id="plot" aria-label="Anomaly score by elapsed time. Click to select a window."><svg id="trace" aria-hidden="true"></svg><div id="tip" class="tip" hidden></div></div>
 <div class="controls"><div class="playgroup">${action('prev','skip-back','Previous window')}${action('play','play','Play replay','btn-icon play')}${action('next','skip-forward','Next window')}</div>
 ${selector('speed','Replay speed',[.5,1,2,4,8].map(v=>opt(v,v+'×',speed)).join(''),'compact')}
 <input aria-label="Selected window" id="scrub" type="range" min="1" max="${run.windows.length}" step="1" value="${index+1}"><div class="position" id="position"></div></div>
 </section>
 <aside class="card equipment"><div class="machine"><div class="row"><h2>Chiller overview</h2><span class="small">RP-1043</span></div><img src="chiller.png" alt="Illustration of a water-cooled chiller"></div><div class="equipment-data" id="readings"></div></aside></div>
 <div class="grid bottom"><section class="card"><div class="row card-head"><h2>Sensor readings</h2>${link('sensors','All 23 sensors')}</div><div class="tablebox"><table><thead><tr><th>Sensor</th><th>Reading</th><th>Recent trend</th></tr></thead><tbody id="sensorRows"></tbody></table></div></section>
 <section class="card"><div class="row card-head"><h2>Recent alarms</h2>${link('log','View log')}</div><div id="recent"></div></section></div>`+footerText()
}
function currentMetrics(){
 const w=cur(),raw=w.warning,confirmed=w.confirmed;
 const a=raw?'red':'teal',b=confirmed?'red':raw?'gold':'gray';
 const steps=raw&&(!confirmed||w.count>=3)?'<div class="dots" aria-hidden="true">'+[1,2,3].map(i=>`<span class="${w.count>=i?(confirmed?'hot':'done'):''}"></span>`).join('')+'</div>':'';
 const hist=run.windows.slice(Math.max(0,index-35),index+1);
 return metric('Anomaly score','activity','blue',fmt(w.score,3),'Threshold '+fmt(data.threshold,3),spark(hist.map(e=>e.score)))+
 metric('Primary detector',raw?'triangle-alert':'circle-check',a,raw?'Warning':'Clear',raw?'Above threshold':'At or below threshold','',a)+
 metric('Secondary check',confirmed?'shield-alert':raw?'clock-3':'shield-check',b,confirmed?'Confirmed':raw?'Pending':'Standby',
 confirmed?(w.bypass?'Strong signal or low flow':w.count===1?'Steady conditions':w.count+' consecutive warnings'):raw?w.count+' of 3 consecutive warnings':'No warning to confirm',steps,b)+
 metric('Cooling load','snowflake','blue',fmt(w.load)+' <small>RT</small>',w.restart?'First window in segment':w.changing?'Changing conditions':'Steady conditions',spark(hist.map(e=>e.load),'#0c9b92'))
}
function sensorRow(i,full=false){
 const w=cur(),s=data.sensors[i],q=w.questionable.includes(s.code),values=run.windows.slice(Math.max(0,index-29),index+1).map(z=>z.questionable.includes(s.code)?null:z.readings[i]);
 const shown=q?pill('gold','Check sensor','circle-alert'):`<b>${fmt(w.readings[i],2)}</b> <span class="muted">${s.unit}</span>`;
 return `<tr><td>${s.label}</td>${full?`<td class="muted">${s.code}</td>`:''}<td>${shown}</td><td>${values.includes(null)||values.length<2?'—':spark(values,['#2463ee','#0b9a94','#7b60df','#dc8422'][i%4])}</td></tr>`;
}
function drawReadings(){
 const w=cur(),rs=w.readings;
 const datum=(img,k,v)=>`<div class="datum">${icon(img)}<span>${k}</span><b>${v}</b></div>`;
 $('readings').innerHTML=datum('zap','Power draw',fmt(rs[6])+' kW')+datum('thermometer','Chilled water out',fmt(rs[1])+' °F')+datum('waves','Condenser flow',fmt(rs[7])+' gpm')+datum('gauge','Evaporator pressure',fmt(rs[4])+' psi');
 $('sensorRows').innerHTML=[0,2,3,5,9].map(i=>sensorRow(i)).join('');
}
function recent(){
 let groups=episodes.filter(g=>g.first.index<=index+1).slice(-4).reverse();
 $('recent').innerHTML=groups.map(g=>{
  const active=g.last.index>=index+1,confirmed=g.confirmation&&g.confirmation.index<=index+1;
  const name=confirmed?'Confirmed alarm':active?'Awaiting confirmation':'Unconfirmed warning';
  const tone=confirmed?'red':'gold';
  return `<button class="eventrow" data-go="${g.first.index}"><span class="inline"><span class="icon ${tone}">${icon(confirmed?'shield-alert':'triangle-alert')}</span><span><strong>${name}</strong><span class="sub" style="display:block">Window ${g.first.index} &nbsp;·&nbsp; ${clock(elapsed(g.first))}</span></span></span>
  ${pill(active?tone:'gray',active?'Active':'Ended')}${icon('chevron-right')}</button>`
 }).join('')||'<p class="empty">No warnings through this window.</p>';
}
function update(){
 const w=cur();$('metrics').innerHTML=currentMetrics();drawReadings();recent();
 updateDiagnosis(w);
 const trend=data.trend?.runs[run.id],withheld=trend?.filtered?.includes(w.index);
 $('trend-note').hidden=!(withheld||trend?.guarded_added.includes(w.index));
 $('trend-note').textContent=withheld?'Filtered in the experiment · The heat readings disagree. This monitor shows the original warning and diagnosis.':'Experimental warning · Recent scores stayed high and thermal readings agreed. The original detector is clear for this window.';
 $('metrics').querySelector('.metric').title='Score '+fmt(w.score,6)+' / threshold '+fmt(data.threshold,6);
 let brief=document.getElementById('summary');
 if(!brief){brief=document.createElement('div');brief.id='summary';brief.className='inline';$('plot').before(brief)}
 brief.innerHTML=pill(w.warning?'red':'teal',w.warning?'Primary · Warning':'Primary · Clear')+pill(w.confirmed?'red':w.warning?'gold':'gray',w.confirmed?'Secondary · Confirmed':w.warning?'Secondary · Pending':'Secondary · Standby');
 const slider=$('scrub');slider.value=w.index;slider.style.setProperty('--progress',100*index/(run.windows.length-1)+'%');
 slider.setAttribute('aria-valuetext',`Window ${w.index} of ${run.windows.length}`);
 $('position').innerHTML=`Window ${w.index} / ${run.windows.length}<small>${clock(elapsed(w))} elapsed</small>`;
 document.querySelector('[data-action=prev]').disabled=index===0;document.querySelector('[data-action=next]').disabled=index===run.windows.length-1;
 drawChart()
}
function drawChart(){
 const plot=$('plot');if(!plot)return;
 const width=plot.clientWidth,height=plot.clientHeight;if(!width||!height)return;
 const small=width<520,left=small?32:39,right=small?19:25,top=24,bottom=height-34;
 const all=run.windows,w=cur(),end=elapsed(all.at(-1)),duration=scope==='all'?end:Math.min(+scope*3600,end);
 const start=Math.max(0,Math.min(end-duration,elapsed(w)-duration/2));
 const x=t=>left+(t-start)/duration*(width-left-right), y=v=>bottom-v*(bottom-top);
 plotSize={width,left,right,start,duration};
 const points=all.filter(e=>elapsed(e)>=start&&elapsed(e)<=start+duration);
 let html='<defs><linearGradient id="shade" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#3478ff" stop-opacity=".24"/><stop offset="1" stop-color="#3478ff" stop-opacity=".018"/></linearGradient></defs>';
 const grid=(x1,y1,x2,y2,stroke,pattern='')=>`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${stroke}" stroke-dasharray="${pattern}"/>`;
 const label=(xx,yy,v,anchor='middle',color='#64748b',size=12)=>`<text x="${xx}" y="${yy}" text-anchor="${anchor}" fill="${color}" font-size="${size}" font-weight="470">${v}</text>`;
 for(let i=0;i<=5;i++){
  const yy=y(i/5);html+=grid(left,yy,width-right,yy,'#e1e8f1',i?'3 4':'')+label(left-9,yy+4,fmt(i/5),'end');
 }
 const tick=(scope==='all'?(small?4:width<680?3:2)*3600:scope==='3'?(small?60:30)*60:(small?20:10)*60);
 for(let t=Math.ceil(start/tick)*tick;t<=start+duration;t+=tick){
  if(x(t)>width-19)continue;
  html+=label(x(t),bottom+23,clock(t).slice(0,5))
 }
 let groups=[];
 points.forEach(e=>{if(!groups.length||e.restart)groups.push([]);groups.at(-1).push(e)});
 for(const g of groups){
  const path=g.map((e,i)=>(i?'L':'M')+fmt(x(elapsed(e)),2)+' '+fmt(y(e.score),2)).join(' ');
  html+=`<path d="${path} L${x(elapsed(g.at(-1)))} ${bottom} L${x(elapsed(g[0]))} ${bottom} Z" fill="url(#shade)"/>
  <path d="${path}" fill="none" stroke="#2b65ed" stroke-width="2.3" stroke-linejoin="round" stroke-linecap="round"/>`;
  if(g.length===1)html+=`<circle cx="${x(elapsed(g[0]))}" cy="${y(g[0].score)}" r="2.3" fill="#2b65ed"/>`;
 }
 html+=`<line x1="${left}" y1="${y(data.threshold)}" x2="${width-right}" y2="${y(data.threshold)}" stroke="#ed6a69" stroke-width="1.65" stroke-dasharray="6 5"/>`;
 const xx=x(elapsed(w)),yy=y(w.score),tx=Math.min(width-right-27,Math.max(left+26,xx));
 html+=grid(xx,top,xx,bottom,'#3268dc','4 4')+`<circle cx="${xx}" cy="${yy}" r="10" fill="#285bec" opacity=".13"/><circle cx="${xx}" cy="${yy}" r="5.7" fill="#2360e9" stroke="white" stroke-width="2.6"/>`;
 const ty=yy<55?yy+14:yy-37;
 html+=`<rect x="${tx-26}" y="${ty}" rx="6" width="52" height="24" fill="#205be3"/>`+label(tx,ty+16,fmt(w.score,3),'middle','#fff',12);
 $('trace').innerHTML=html;
}
function hit(e){
 const {width,left,right,start,duration}=plotSize;
 const xx=e.clientX-$('plot').getBoundingClientRect().left;
 const t=start+Math.max(0,Math.min(1,(xx-left)/(width-left-right)))*duration;
 return run.windows.reduce((p,w)=>Math.abs(elapsed(w)-t)<Math.abs(elapsed(p)-t)?w:p);
}
function bindPlot(){
 const plot=$('plot');
 chartWatch=new ResizeObserver(()=>drawChart());chartWatch.observe(plot);
 plot.onclick=e=>seek(hit(e).index-1);
 plot.onpointermove=e=>{
  if(e.pointerType==='touch'||timer||!plotSize)return;
  const w=hit(e),tt=$('tip');
  const xx=e.clientX-plot.getBoundingClientRect().left;
  tt.hidden=false;tt.innerHTML=`<strong>Window ${w.index} · ${clock(elapsed(w))}</strong><br>Score &nbsp; ${fmt(w.score,4)}<br><small>${w.confirmed?'Warning · Confirmed':w.warning?'Warning · Pending':'Clear · Standby'}${w.restart?' · Reset':''}</small>`;
  tt.style.left=Math.max(0,xx+tt.offsetWidth+15>plot.clientWidth?xx-tt.offsetWidth-12:xx+12)+'px'
 };
 plot.onpointerleave=()=>$('tip').hidden=true;
}
