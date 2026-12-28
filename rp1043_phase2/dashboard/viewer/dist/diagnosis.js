'use strict';
// Taking an alternative model for comparison never modifies either alarm.
let classifier, comparison=false;
const cfg=()=>data.diagnosis;
const modelName=()=>cfg().models[classifier];
const prediction=w=>classifier===cfg().selected?w.diagnosis:w.alternatives[classifier];
const diagnosisFor=w=>{
 const p=prediction(w);
 return p.status==='identified'?cfg().names[p.top]:({clear:'No active warning',pending:'Awaiting confirmation',uncertain:'Uncertain'})[p.status]
};
const ranked=p=>p.scores.map((score,i)=>({i,score})).sort((a,b)=>b.score-a.score);
const percent=v=>fmt(v*100,1)+'%';
const modelControl=()=>selector('classifier','Diagnosis model',Object.entries(cfg().models)
 .map(([id,name])=>opt(id,name+(id===cfg().default?' · Default':''),classifier)).join(''),'compact diag-select');
function explanation(w){
 const p=prediction(w),[a,b]=ranked(p);
 if(p.status==='clear')return 'The detector has not raised a warning for this window.';
 if(p.status==='pending')return 'The primary warning stays visible while the secondary check waits.';
 if(p.status==='identified')return 'The strongest fault match passed both score checks.';
 if(a.i===0)return 'The classifier favors healthy operation despite the confirmed warning.';
 if(a.score<cfg().min_score)return 'The strongest fault match is below the 55% score minimum.';
 return 'The two strongest matches are less than 15 percentage points apart.';
}
function diagnosisPanel(w){
 const p=prediction(w),isNamed=p.status==='identified',tone=isNamed?'blue':p.status==='clear'?'gray':'gold';
 const max=p.scores[p.top];
 return `<div class="diag-heading"><span class="icon ${tone}">${icon(isNamed?'scan-line':p.status==='uncertain'?'circle-help':p.status==='clear'?'shield-check':'clock-3')}</span>
 <div><div class="diag-caption">${isNamed?'Predicted fault':'Fault diagnosis'}</div><strong>${diagnosisFor(w)}</strong></div></div>
 <div class="diag-explain">${isNamed?`<div class="diag-caption">Model score</div><div class="diag-score"><strong>${percent(max)}</strong><span><i style="width:${100*max}%"></i></span></div>`:explanation(w)}</div>
 <div class="diag-change"><span class="diag-caption">Diagnosis model</span>${modelControl()}</div>
 <button class="link" data-action="dx-detail">View details ${icon('chevron-right')}</button>`
}
function updateDiagnosis(w){
 const box=$('diagnosis');
 if(!box)return;
 // Keep the model selector focused during automatic playback.
 if(box.querySelector('#classifier')){
  const el=document.createElement('div');el.innerHTML=diagnosisPanel(w);
  for(const key of ['.diag-heading','.diag-explain'])box.querySelector(key).replaceWith(el.querySelector(key));
 }else box.innerHTML=diagnosisPanel(w);
}
function explanationDetails(w){
 if(!w.confirmed || !['combined','thermal'].includes(classifier))return '';
 const combined=classifier==='combined';
 const contributors=combined?w.voters:[];
 const basis=contributors.length
 ? 'Extra Trees was uncertain. '+contributors.map(k=>cfg().models[k]).join(' + ')+' agreed on the fault. Their average scores passed both checks.'
 :combined?(prediction(w).status==='identified'?'Extra Trees passed both checks. The combined method kept its diagnosis.':'Extra Trees was uncertain. The other models did not reach the required agreement and score for either target fault.')
 :'The thermal specialist uses current and smoothed changes from healthy operation at similar loads.';
 const signals=cfg().evidence_labels.map((label,i)=>{
   const z=w.thermal_evidence[i];
   return '<div class="thermal-line"><span>'+label+'</span><b>'+(z>0?'+':'')+fmt(z,2)+'</b></div>'
 }).join('');
 return '<div class="thermal-box"><b>How this result was reached</b><p>'+basis+'</p><details><summary>Thermal readings vs. healthy operation</summary>'+signals+'<p>These smoothed differences use the typical spread of healthy readings as one unit. Positive means above the healthy reference. These values give context and do not measure how much each sensor caused the prediction.</p></details></div>';
}
function diagnosisDetail(){
 const w=cur(),p=prediction(w),active=w.confirmed;
 const ranks=ranked(p).map(({score,i})=>`<div class="score-row"><span>${cfg().names[i]}</span><div class="meter"><i style="width:${100*score}%;background:${p.top===i?'#245fed':'#83a5e7'}"></i></div><b>${percent(score)}</b></div>`).join('');
 showDialog('Fault diagnosis · Window '+w.index,`<div class="copy diag-copy">
 <div class="pair"><div><div class="diag-caption">Model output</div><b>${diagnosisFor(w)}</b></div><div><div class="diag-caption">Recorded lab condition</div><b>${esc(run.name)}</b></div></div>
 <p>${explanation(w)}</p>${explanationDetails(w)}
 ${active?`<h3>${modelName()} · Class scores</h3><div class="ranks">${ranks}</div><p class="muted">Scores show how the model ranks the seven possibilities. A score of 80% does not mean 80% certainty.</p>`:
 `<p>Scores stay hidden until the alarm is confirmed. Review the timeline for the next change.</p>`}
 <h3>When a fault name appears</h3>
 <p>The alarm must be confirmed. The highest score must belong to a fault, reach at least 55%, and lead the next score by at least 15 percentage points. Otherwise the dashboard shows “Uncertain” for that confirmed alarm.</p>
 <p>These are experimental display rules. The classifier learned from single-fault experiments on one chiller. It can miss mild faults and give an incorrect diagnosis.</p>
 <button class="btn primary" data-action="compare">Compare classifiers</button></div>`,false)
}
function firstMatch(e){
 for(let i=e.first.index-1;i<e.last.index;i++){
  const w=run.windows[i];if(prediction(w).status==='identified')return w
 }
 return null
}
function episodeDiagnosis(e){
 const w=firstMatch(e);
 if(!w)return e.confirmation?'Uncertain':'—';
 return `<button class="link" title="Open window ${w.index}" data-go="${w.index}">${diagnosisFor(w)} · ${w.index}</button>`
}
function performanceNav(){
 return `<div class="section-tabs" aria-label="Performance views">
 <button class="${comparison?'':'on'}" data-action="detection" aria-pressed="${!comparison}">Detection</button>
 <button class="${comparison?'on':''}" data-action="classification" aria-pressed="${comparison}">Fault classification</button>
 </div>`
}
function targetComparison(){
 if(split!=='test')return '';
 const models=cfg().shown.test;
 const cells=['rl','cf'].map(c=>{
  const row=models.combined.by_class[c],old=models.extra.by_class[c];
  const run=data.runs.find(r=>r.split==='test'&&r.family===c);
  const start=run.windows.find(w=>w.confirmed&&w.voters.length&&cfg().classes[w.alternatives.combined.top]===c);
  const replay=start?'<button class="link" data-compare-replay="'+run.id+'" data-window="'+start.index+'">Replay a new diagnosis '+icon('chevron-right')+'</button>':'';
  return '<div><b>'+esc(run.name)+'</b><div class="target-count">'+old.correct+' → <strong>'+row.correct+'</strong> <small>of '+row.windows+' correct</small></div><p>'+row.confirmed+' confirmed · '+row.uncertain+' uncertain · '+row.wrong+' wrong</p>'+replay+'</div>';
 }).join('');
 return '<section class="card target"><div class="row card-head"><h2>Mild faults after confirmation</h2><span class="small">Extra Trees → Combined</span></div><div class="target-pair">'+cells+'</div><p class="subnote">Counts include every window in each run. These runs informed the combined rule. One retraining check produced more wrong names on healthy data before the warning checks. Validation on another chiller is pending.</p></section>'
}
function comparisonPage(){
 const d=cfg(),scores=d.metrics[split],summary=d.shown[split][classifier],present=Object.keys(summary.by_class).length;
 const n=Object.values(summary.by_class).reduce((sum,row)=>sum+row.windows,0);
 const models=Object.keys(scores).sort((a,b)=>scores[b].f1-scores[a].f1);
 const partial=present<7;
 const rows=models.map(k=>{
  const m=scores[k];
  return `<tr class="${k===classifier?'selected-row':''}"><td><button class="link" data-model="${k}">${d.models[k]}</button>${k===d.default?'<span class="default-label">Default</span>':''}</td><td>${percent(m.accuracy)}</td><td>${partial?'—':percent(m.precision)}</td><td>${partial?'—':percent(m.recall)}</td><td>${partial?'—':`<b>${percent(m.f1)}</b>`}</td><td><button class="link" data-matrix="${k}">Matrix ${icon('grid-2x2')}</button></td></tr>`
 }).join('');
 const breakdown=evaluation().map(({run:r,n,c})=>{
  const v=r.windows.filter(w=>prediction(w).status==='identified'),correct=v.filter(w=>d.classes[prediction(w).top]===r.family).length;
  const replay=v[0]||r.windows.find(w=>w.confirmed)||r.windows[0];
  return `<tr><td>${esc(r.name)}</td><td>${n}</td><td>${c}</td><td>${c-v.length}</td><td>${correct}</td><td>${v.length-correct}</td><td><button class="link" data-replay="${esc(r.id)}" data-window="${replay.index}">Replay ${icon('chevron-right')}</button></td></tr>`
 }).join('');
 return heading('Model performance')+performanceNav()+targetComparison()+`<section class="card compare">
 <div class="row card-head"><h2>Classifiers on all windows</h2><span class="small">${n.toLocaleString()} windows · ${present} classes present</span></div>
 <div class="tablebox"><table><thead><tr><th>Model</th><th>Accuracy</th><th>Macro precision</th><th>Macro recall</th><th>Macro F1</th><th>Confusion</th></tr></thead><tbody>${rows}</tbody></table></div>
 <p class="subnote">${partial?'This set contains only '+present+' of the seven classes. Only overall accuracy is shown.':'Each class counts equally in the macro scores. F1 balances precision and recall.'} These scores use the top class on every window. Combined uses score checks to resolve uncertain Extra Trees predictions. Only confirmed warnings can display a name.</p></section>
 <div class="row dx-heading"><h2>Diagnoses after confirmation</h2>${modelControl()}</div>
 <div class="metrics">
 ${metric('Confirmed windows','shield-alert','red',summary.confirmed.toLocaleString(),'Passed the secondary check')}
 ${metric('Named diagnoses','scan-line','blue',summary.identified.toLocaleString(),pct(summary.identified,summary.confirmed)+' of confirmed windows')}
 ${metric('Uncertain','circle-help','gold',summary.uncertain.toLocaleString(),'Confirmed without a fault name')}
 ${metric('Correct diagnoses','circle-check','teal',summary.correct+' <small>/ '+summary.identified+'</small>',pct(summary.correct,summary.fault_windows)+' of all fault windows')}
 </div>
 <section class="card"><div class="row card-head"><h2>${modelName()} by lab condition</h2></div>
 <div class="tablebox"><table><thead><tr><th>Recorded condition</th><th>Windows</th><th>Confirmed</th><th>Uncertain</th><th>Correct names</th><th>Wrong names</th><th></th></tr></thead><tbody>${breakdown}</tbody></table></div>
 <p class="subnote">A wrong name on a healthy run is a false diagnosis. All windows come from one research chiller. Adjacent windows can describe the same incident.</p></section>`+footerText()
}
function matrixDialog(k){
 const d=cfg(),m=d.metrics[split][k],code=['Healthy','Cond. flow','Evap. flow','Low charge','High charge','Fouling','Gas'];
 showDialog(d.models[k]+' · Confusion matrix',`<p class="subnote">${splitNames[split]} · Each row is the recorded condition. Columns are the top predictions before confirmation. Counts on the diagonal are correct.</p>
 <div class="tablebox"><table class="matrix"><thead><tr><th>Lab condition</th>${code.map(c=>`<th>${c}</th>`).join('')}</tr></thead>
 <tbody>${m.confusion.map((row,i)=>`<tr><td>${d.names[i]}</td>${row.map((v,j)=>`<td class="${v?i===j?'match':'miss':''}">${v||'·'}</td>`).join('')}</tr>`).join('')}</tbody></table></div>
 <p class="subnote">Flow columns refer to reduced water flow. Gas means non-condensable gas. Low and high charge refer to refrigerant.</p>`,true)
}
function diagnosticExport(rows){
 if(view==='monitor'){
  rows[0].push('classifier','diagnosis_status','displayed_fault','raw_top_class','decision_basis',...cfg().classes.map(c=>'score_'+c));
  run.windows.forEach((w,i)=>{const p=prediction(w);rows[i+1].push(modelName(),p.status,p.status==='identified'?diagnosisFor(w):'',cfg().names[p.top],classifier==='combined'?(w.voters.length?w.voters.join('+'):'extra'):classifier,...p.scores)})
 }else if(view==='log'){
  rows[0].push('classifier','first_named_window','first_named_fault');
  episodes.filter(e=>filter==='all'||(filter==='confirmed')===!!e.confirmation).forEach((e,i)=>{
   const w=firstMatch(e);rows[i+1].push(modelName(),w?.index??'',w?diagnosisFor(w):'')
  });
 }else if(comparison){
  const out=[['split','model','original_validation_winner','default','accuracy','macro_precision','macro_recall','macro_f1','confirmed','named','uncertain','correct_names','wrong_names','fault_windows']];
  for(const [k,m] of Object.entries(cfg().metrics[split])){
   const z=cfg().shown[split][k],whole=Object.keys(z.by_class).length===7;
   out.push([split,cfg().models[k],+(k===cfg().selected),+(k===cfg().default),m.accuracy,whole?m.precision:'',whole?m.recall:'',whole?m.f1:'',z.confirmed,z.identified,z.uncertain,z.correct,z.wrong,z.fault_windows])
  }
  return out
 }
 return rows
}
document.addEventListener('click',e=>{
 const b=e.target.closest('button');if(!b||!data)return;
 if(b.dataset.compareReplay){classifier='combined';choose(b.dataset.compareReplay,+b.dataset.window);navigate('monitor');return}
 if(b.dataset.matrix){matrixDialog(b.dataset.matrix);return}
 if(b.dataset.model){classifier=b.dataset.model;render();return}
 if(b.dataset.replay){choose(b.dataset.replay,+b.dataset.window);navigate('monitor');return}
 switch(b.dataset.action){
  case 'dx-detail':diagnosisDetail();break;
  case 'compare':modal.close();comparison=true;split=run.split;navigate('performance');break;
  case 'classification':comparison=true;render();break;
  case 'detection':comparison=false;render();break;
 }
});
document.addEventListener('change',e=>{
 if(e.target.id==='classifier'){classifier=e.target.value;stop();render();notify('Diagnosis model · '+modelName())}
});
