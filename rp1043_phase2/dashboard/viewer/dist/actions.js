function logPage(){
 const selected=episodes.filter(e=>filter==='all'||(filter==='confirmed')===!!e.confirmation);
 const confirmed=episodes.filter(e=>e.confirmation).length;
 const flagged=run.windows.filter(w=>w.warning).length;
 const total=run.windows.filter(w=>w.confirmed).length;
 return heading('Alarm log')+`<p class="section-sub">${splitNames[run.split]} · ${esc(run.name)} · ${dateOf(run)}. Select an episode to inspect its first warning. First diagnosis uses ${modelName()}.</p>
 <div class="metrics">${metric('Warning episodes','bell-ring','gold',episodes.length,'Grouped across the full run')+metric('Confirmed episodes','shield-alert','red',confirmed,'Secondary alarm raised')+metric('Unconfirmed episodes','clock-3','gray',episodes.length-confirmed,'Ended before confirmation')+metric('Flagged windows','activity','blue',flagged+' <small>/ '+run.windows.length+'</small>',total+' confirmed windows')}</div>
 <section class="card"><div class="row card-head"><div class="inline"><h2>Warning episodes</h2><span class="count">${selected.length}</span></div>
 ${selector('filter','Filter alarm log',[['all','All episodes'],['confirmed','Confirmed'],['unconfirmed','Unconfirmed']].map(([k,v])=>opt(k,v,filter)).join(''),'compact')}</div>
 ${selected.length?`<div class="tablebox"><table><thead><tr><th>Start elapsed</th><th>Windows</th><th>Peak score</th><th>Onset</th><th>Secondary check</th><th>First confirmed</th><th>First diagnosis</th><th></th></tr></thead><tbody>
 ${selected.map(e=>`<tr data-go="${e.first.index}"><td><button class="link" data-go="${e.first.index}">${clock(elapsed(e.first))}</button></td><td>${e.first.index}–${e.last.index}</td><td>${fmt(e.peak.score,3)}</td><td>${onset(e.first)}</td><td>${e.confirmation?pill('red','Confirmed','shield-alert'):pill('gold','Unconfirmed','clock-3')}</td><td>${e.confirmation?`<button class="link" data-go="${e.confirmation.index}">Window ${e.confirmation.index}</button>`:'—'}</td><td>${episodeDiagnosis(e)}</td><td>${icon('chevron-right')}</td></tr>`).join('')}
 </tbody></table></div>`:'<p class="empty">No matching alarm episodes for this run.</p>'}
 <p class="subnote">An episode groups consecutive warnings. A cleared score or an interruption starts a new sequence. The log includes the whole recording.</p></section>`+footerText()
}
function onset(w){return w.restart?'New segment':w.changing?'Operating change':'Steady operation'}
function rateBar(v,n,other=false){
 return `<div class="split-stat ${other?'second':''}"><span><i style="width:${v/n*100}%"></i></span>${v} / ${n}</div>`
}
function evaluation(){
 return data.runs.filter(r=>r.split===split).map(r=>({run:r,healthy:r.family==='normal',n:r.windows.length,p:r.windows.filter(w=>w.warning).length,c:r.windows.filter(w=>w.confirmed).length}));
}
function trendComparison(rows){
 const study=data.trend;
 if(!study)return '';
 const faults=rows.filter(z=>!z.healthy);
 const targets=faults.filter(z=>study.runs[z.run.id].guarded_added.length);
 const cells=targets.map(({run:r,n})=>{
  const {base,guarded,guarded_added,checked=guarded}=study.runs[r.id];
  return '<div><b>'+esc(r.name)+'</b><div class="target-count">'+base.primary+' → <strong>'+checked.primary+'</strong> <small>of '+n+' flagged</small></div>'+
   '<p>'+pct(base.primary,n)+' → '+pct(checked.primary,n)+' · First warning stays at window '+base.first+'</p>'+
   '<p>Confirmed '+base.confirmed+' → '+checked.confirmed+' · Correct names with Combined '+base.correct+' → '+checked.correct+'</p>'+
   '<button class="link" data-replay="'+esc(r.id)+'" data-window="'+guarded_added[0]+'">Inspect window '+guarded_added[0]+' '+icon('chevron-right')+'</button></div>';
 }).join('');
 const controls=rows.filter(z=>z.healthy);
 const healthy=controls.reduce((a,z)=>a+z.n,0);
 const change=controls.find(z=>study.runs[z.run.id].filtered?.length);
 const raw=controls.reduce((a,z)=>a+study.runs[z.run.id].guarded.primary,0);
 let note=healthy?'Healthy warnings stayed at '+raw+' of '+healthy+' in this set.':'This set has no healthy run.';
 let example='';
 if(change){
  const r=study.runs[change.run.id];
  note='This healthy run had '+r.guarded.episodes+' warning episodes in both modes. The check filtered '+r.filtered.length+' windows during a heat imbalance.';
  example='<div class="target-pair"><div><b>False warnings · Reversed schedule</b><div class="target-count">'+r.guarded.primary+' → <strong>'+r.checked.primary+'</strong> <small>of '+healthy+' healthy windows</small></div>'+
    '<p>Confirmed '+r.guarded.confirmed+' → '+r.checked.confirmed+' · Wrong names '+r.guarded.wrong+' → '+r.checked.wrong+'</p>'+
    '<button class="link" data-replay="'+esc(change.run.id)+'" data-window="'+r.filtered[0]+'">Inspect window '+r.filtered[0]+' '+icon('chevron-right')+'</button></div></div>';
 }
 const checks=study.checks;
 const table=checks?'<details class="trend-checks" open><summary>False warnings before and after filtering</summary>'+
   '<div class="tablebox"><table><thead><tr><th>Retraining check</th><th>Earlier trend</th><th>With filter</th><th>Episodes</th></tr></thead><tbody>'+
   [['charge','Charge levels'],['rotation','Fixed faults'],['pairs','Six new splits']].map(([key,label])=>{
     const c=checks[key];
     return '<tr><td>'+label+'</td><td>'+c.previous+' · '+pct(c.previous,c.n)+'</td><td><b>'+c.checked+' · '+pct(c.checked,c.n)+'</b></td><td>'+c.episodes_before+' → '+c.episodes_after+'</td></tr>'
   }).join('')+'</tbody></table></div><p class="subnote">Each row reuses 2,537 healthy windows on one chiller. All previously detected fault windows were retained. Results varied across training splits.</p></details>':'';
 return '<section class="card target trend-study"><div class="row card-head"><h2>Thermal trend experiment</h2><span class="small">'+(change?'Trend → Filtered trend':'Original → Filtered trend')+'</span></div>'+
  (cells?'<div class="target-pair">'+cells+'</div>':example||'<p class="subnote">All detectors flagged the same windows in this set.</p>')+
  '<p class="subnote">'+note+' The monitor uses the original detector.</p>'+table+'</section>';
}
function performancePage(){
 if(comparison)return comparisonPage();
 const rows=evaluation(),sum=(healthy,key)=>rows.filter(r=>r.healthy===healthy).reduce((a,e)=>a+e[key],0);
 const h=sum(true,'n'),f=sum(false,'n'),p=sum(false,'p'),c=sum(false,'c'),fp=sum(true,'p'),fc=sum(true,'c');
 const context={test:'The main test covers six fault runs and two healthy controls.',stress:'The stress test pairs a reversed healthy schedule with an unsteady 40% undercharge run.',extra:'This set contains one 6% fouling run. It has no healthy control for estimating false alarms.',validation:'The detector cutoff was calibrated on the healthy runs in this set.'}[split];
 return heading('Detector performance')+performanceNav()+`<p class="section-sub">${context} Each window covers about four minutes.</p><div class="metrics">
 ${metric('Primary recall','activity','blue',pct(p,f),p.toLocaleString()+' of '+f.toLocaleString()+' fault windows')+metric('Confirmed recall','shield-check','teal',pct(c,f),c.toLocaleString()+' of '+f.toLocaleString()+' fault windows')+metric('Primary false alarms','triangle-alert','gold',pct(fp,h),h?fp+' of '+h+' healthy windows':'No healthy windows')+metric('Confirmed false alarms','bell','red',pct(fc,h),h?fc+' of '+h+' healthy windows':'No healthy windows')}
 </div>${trendComparison(rows)}<section class="card"><div class="row card-head"><h2>Results by recorded condition</h2><span class="count">${rows.length} runs</span></div><div class="tablebox"><table><thead><tr><th>Lab condition</th><th>Primary warnings</th><th>Confirmed warnings</th><th>Unconfirmed</th><th></th></tr></thead><tbody>
 ${rows.map(({run:r,n,p,c})=>`<tr data-go="1" data-run="${esc(r.id)}"><td>${esc(r.name)}</td><td>${rateBar(p,n)}</td><td>${rateBar(c,n,true)}</td><td>${p-c}</td><td><button class="link">Replay ${icon('chevron-right')}</button></td></tr>`).join('')}</tbody></table></div>
 <div class="subnote">Recall is the share of fault windows flagged. False alarms are flags during healthy windows. The lab supplied the condition names. Use Fault classification to see predictions for specific causes.</div></section>`+footerText()
}
function showDialog(title,html,wide=false){
 stop();modal.classList.toggle('wide',wide);
 modal.innerHTML=`<div class="row card-head"><h2 id="dialogTitle">${title}</h2>${action('close','x','Close')}</div>${html}`;
 modal.showModal();modal.scrollTop=0;
}
function showSensors(){
 showDialog('Sensor readings · Window '+cur().index,`<p class="subnote">Mean of 24 samples per sensor. Trends cover up to 30 windows ending here. An onboard reading is marked for review if any sample differs from its lab reference by more than 4°F.</p>
 <div class="tablebox"><table><thead><tr><th>Sensor</th><th>Code</th><th>Reading</th><th>Recent trend</th></tr></thead><tbody>${data.sensors.map((_,i)=>sensorRow(i,true)).join('')}</tbody></table></div>`,true)
}
function help(){
 showDialog('How detection works',`<div class="copy">
 <p>This is a replay of 19 recorded ASHRAE RP-1043 laboratory runs. It has no connection to live equipment. The selected experiment names describe the known lab conditions.</p>
 <h3>1. Primary warning</h3><p>The saved detector evaluates 23 channels over 24 readings, about four minutes. A score above ${fmt(data.threshold,6)} raises a warning immediately. Scores range from 0 to 1 and are not fault probabilities.</p>
 <h3>2. Secondary confirmation</h3><p>When a warning starts during an operating change or at the first window after a gap or restart, confirmation waits for three consecutive warnings. The original warning remains visible. Under steady conditions, confirmation is immediate.</p>
 <p>A score of ${fmt(data.strong,2)} or higher, or a direct low-flow warning, confirms immediately. A clear window or a break in readings resets the count. Confirmation reflects persistence or signal strength. It cannot establish the cause of a fault.</p>
 <h3>3. Fault diagnosis</h3><p>After confirmation, a classifier checks six fault types and healthy operation. A fault name requires a model score of at least 55% and a lead of 15 percentage points over the runner-up. If the top match is healthy or the evidence is weak, the dashboard shows “Uncertain”. A named fault is a prediction, and the lab condition shown in the run menu is the recorded answer.</p>
 <p>Combined keeps the original Extra Trees diagnosis. When that model is uncertain, at least two of XGBoost, LSTM and the thermal specialist must agree on undercharge or condenser fouling. The average of the agreeing scores must pass the same checks. Changing models leaves both warnings untouched. The combined rule was developed on these recordings.</p>
 <h3>Thermal trend experiment</h3><p>Performance → Detection compares the original primary warning with an experimental version. It adds a warning when several elevated scores are backed by changes in the chiller’s heat transfer or compressor readings. A consistency check can withhold a warning if thermal readings disagree over successive windows. The monitor labels both added and filtered windows separately. All charts, alarm logs and diagnoses still use the original detector.</p>
 <h3>Reading the timeline</h3><p>Click the chart or move the slider to inspect any window. At 1× the replay advances one window per second. Times are elapsed from the first sample. Gaps in the blue line mark breaks in the recorded measurements. RT means refrigeration tons.</p>
 <p>Use the alarm log for whole episodes and Performance for the comparison across test runs. The confirmed results use the gap-aware rule. All results are from one physical chiller.</p>
 <p><a href="https://doi.org/10.6084/m9.figshare.28435232.v1" target="_blank" rel="noopener">View the RP-1043 data source</a></p>
 <button class="btn primary" data-action="example">Replay a pending warning</button></div>`)
}
function stop(){
 clearInterval(timer);timer=null;
 const b=document.querySelector('[data-action=play]');if(b){b.innerHTML=icon('play');b.title='Play replay';b.setAttribute('aria-label',b.title)}
}
function play(){
 if(timer){stop();return}
 if(index===run.windows.length-1){index=0;update()}
 $('tip').hidden=true;
 const b=document.querySelector('[data-action=play]');b.innerHTML=icon('pause');b.title='Pause replay';b.setAttribute('aria-label',b.title);
 timer=setInterval(()=>{index++;update();if(index===run.windows.length-1)stop()},1000/speed)
}
function seek(n){stop();index=Math.min(run.windows.length-1,Math.max(0,n));if($('tip'))$('tip').hidden=true;update()}
function render(){
 stop();chartWatch?.disconnect();plotSize=null;
 document.querySelectorAll('nav a').forEach(a=>{if(a.dataset.tab===view)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current')});
 main.innerHTML=view==='monitor'?monitor():view==='log'?logPage():performancePage();
 if(view==='monitor'){bindPlot();update()}
}
function navigate(next){
 if(location.hash==='#'+next){view=next;render();window.scrollTo(0,0)}else location.hash=next;
}
function route(){
 if(modal.open)modal.close();
 view=['log','performance'].includes(location.hash.slice(1))?location.hash.slice(1):'monitor';
 render();window.scrollTo(0,0)
}
function notify(message){
 clearTimeout(toastTimer);$('toast').textContent=message;toastTimer=setTimeout(()=>$('toast').textContent='',2600)
}
function exportCSV(){
 let rows,filename;
 if(view==='monitor'){
  filename=run.id+'-windows';
  rows=[['run','condition','split','window','elapsed_start_s','original_start_s','original_end_s','segment','score','threshold','primary_warning','secondary_confirmed','consecutive','changing','restart','bypass','load_RT','questionable_sensors',...data.sensors.map(s=>s.code+' ('+s.unit+')')],
  ...run.windows.map(w=>[run.id,run.name,run.split,w.index,fmt(elapsed(w),2),w.start,w.end,w.segment,w.score,data.threshold,+w.warning,+w.confirmed,w.count,+w.changing,+w.restart,+w.bypass,w.load,w.questionable.join('|'),...w.readings])];
 }else if(view==='log'){
  filename=run.id+'-alarms-'+filter;
  rows=[['run','start','end','elapsed_start_s','peak_score','onset','confirmed','first_confirmation'],
  ...episodes.filter(e=>filter==='all'||(filter==='confirmed')===!!e.confirmation).map(e=>[run.id,e.first.index,e.last.index,fmt(elapsed(e.first),2),e.peak.score,onset(e.first),+!!e.confirmation,e.confirmation?.index??''])];
 }else{
  filename=split+'-performance';
  rows=[['run','condition','split','healthy','windows','primary','confirmed','unconfirmed'],...evaluation().map(r=>[r.run.id,r.run.name,split,+r.healthy,r.n,r.p,r.c,r.p-r.c])];
 }
 if(view==='performance'&&comparison)filename=split+'-classification';
 if(data.trend&&view==='performance'&&!comparison){
  rows[0].push('experimental_primary','experimental_confirmed','experimental_added','experimental_combined_correct','filtered_primary','filtered_confirmed','filtered_windows');
  for(const row of rows.slice(1)){
   const trial=data.trend.runs[row[0]];
   row.push(trial.guarded.primary,trial.guarded.confirmed,trial.guarded_added.length,trial.guarded.correct,trial.checked?.primary??'',trial.checked?.confirmed??'',trial.filtered?.length??'')
  }
 }
 rows=diagnosticExport(rows);
 const csv=rows.map(row=>row.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(',')).join('\r\n');
 const url=URL.createObjectURL(new Blob(['\uFEFF',csv],{type:'text/csv;charset=utf-8;'}));
 const a=document.createElement('a');a.href=url;a.download='rp1043-'+filename.replaceAll(' ','-')+'.csv';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),30000);notify('CSV prepared · '+(rows.length-1)+' rows')
}
document.addEventListener('click',e=>{
 if(!data)return;
 const target=e.target.closest('[data-action],[data-go]');if(!target)return;
 if(target.dataset.go){
  const n=Number(target.dataset.go);
  if(target.dataset.run){const r=data.runs.find(r=>r.id===target.dataset.run);choose(r.id,r.windows.find(w=>w.warning)?.index||1)}
  else index=n-1;
  if(view==='monitor'){seek(index);document.querySelector('.chart-card').scrollIntoView({block:'center',behavior:'smooth'})}else navigate('monitor');
  return;
 }
 switch(target.dataset.action){
 case 'help':help();break;case 'close':modal.close();break;case 'sensors':showSensors();break;
 case 'export':exportCSV();break;case 'log':filter='all';navigate('log');break;
 case 'play':play();break;case 'prev':seek(index-1);break;case 'next':seek(index+1);break;
 case 'example':modal.close();choose('normal b',193);navigate('monitor');break;
 case 'expand':{
  const card=document.querySelector('.chart-card'),on=card.classList.toggle('expanded');
  document.body.classList.toggle('zoom',on);target.innerHTML=icon(on?'minimize-2':'maximize-2');target.title=on?'Collapse chart':'Expand chart';target.setAttribute('aria-label',target.title);break}
 }
});
document.addEventListener('change',e=>{
 const el=e.target;
 switch(el.id){
 case 'run':choose(el.value);render();break;case 'split':split=el.value;render();break;case 'filter':filter=el.value;render();break;
 case 'speed':speed=+el.value;if(timer){stop();play()}break;case 'range':scope=el.value;drawChart();break;
 }
});
document.addEventListener('input',e=>{if(e.target.id==='scrub')seek(+e.target.value-1)});
document.addEventListener('keydown',e=>{
 if(e.key==='Escape'&&document.querySelector('.expanded'))document.querySelector('[data-action=expand]').click();
 if(!data||modal.open||view!=='monitor'||e.target.closest('button,a,select,input')||e.ctrlKey||e.altKey||e.metaKey)return;
 if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();seek(index+(e.key==='ArrowRight'?1:-1))}
 if(e.code==='Space'){e.preventDefault();play()}
});
modal.onclick=e=>{if(e.target===modal){const b=modal.getBoundingClientRect();if(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom)modal.close()}};
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});
async function boot(){
 try{
  if(window.recordedRuns)data=window.recordedRuns;
  else{const resp=await fetch('runs.json');if(!resp.ok)throw Error('Missing experiment results');data=await resp.json()}
  if(!data.runs?.length||data.sensors?.length!==23)throw Error('Incomplete replay');
  classifier=cfg().default;choose('cf12',145);window.addEventListener('hashchange',()=>{document.body.classList.remove('zoom');route()});route()
 }catch(e){console.error(e);main.innerHTML='<div class="load">Could not load the chiller replay. Open the standalone dashboard or start the local server and reload.</div>'}
}
boot();
