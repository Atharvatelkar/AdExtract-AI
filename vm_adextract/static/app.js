const $=id=>document.getElementById(id), token=document.querySelector('meta[name=vm-token]').content;
let inputs=[],mode='Deep',state={},filter='all',offset=0,total=0,selected=null,rows=[],hasLoaded=false,view='batch';
async function api(path,data){const opts={headers:{'X-VM-Token':token}};if(data!==undefined){opts.method='POST';opts.headers['Content-Type']='application/json';opts.body=JSON.stringify(data)}const res=await fetch(path,opts);if(!res.ok){let err=await res.json();throw Error(err.error||'Request failed')}return res.json()}
function msg(s,error=false){for(const id of ['message',...($('pageDialog').open?['pageInlineMessage']:[]),...($('referenceDialog').open?['referenceInlineMessage']:[])]){const el=$(id);el.textContent=s;el.classList.remove('hidden');el.classList.toggle('err',error)}}
function action(fn){return async()=>{try{await fn()}catch(e){msg(e.message,true)}}}
function secs(x){x=Math.round(x||0);return x>=60?Math.floor(x/60)+'m '+x%60+'s':x+'s'}
function updateInputs(){const el=$('selected');el.replaceChildren();if(!inputs.length){el.textContent='No input selected';el.classList.add('empty')}else{el.classList.remove('empty');inputs.forEach(p=>{const d=document.createElement('div');d.className='file-row';d.textContent='▤  '+p;el.append(d)})}$('fileCount').textContent=inputs.length;$('start').disabled=state.running||state.reference_busy||!inputs.length}
function addInputs(items){inputs=[...new Set([...inputs,...items.filter(Boolean)])];updateInputs()}
$('files').onclick=action(async()=>{let r=await api('/api/pick?kind=files');addInputs(r.value||[])});
$('folder').onclick=action(async()=>{let r=await api('/api/pick?kind=folder');addInputs([r.value])});
$('outfolder').onclick=action(async()=>{let r=await api('/api/pick?kind=folder');if(r.value)$('output').value=r.value});
$('add').onclick=()=>{addInputs([$('manual').value.trim()]);$('manual').value=''};
$('manual').onkeydown=e=>{if(e.key==='Enter')$('add').click()};
$('clear').onclick=()=>{inputs=[];updateInputs()};
$('demo').onclick=action(async()=>{const d=await api('/api/demo');inputs=d.files;$('output').value=d.output;updateInputs();msg('Sample PDF selected. Click Start processing to run a real extraction.')});
document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{mode=b.dataset.mode;document.querySelectorAll('[data-mode]').forEach(x=>x.classList.toggle('chosen',x===b))});
$('start').onclick=action(async()=>{if(!inputs.length)throw Error('Select newspapers first.');$('start').disabled=true;await api('/api/start',{paths:inputs,output:$('output').value,mode,device:$('device').value,workers:Number($('workers').value)});hasLoaded=false;selected=null;msg('Batch started. No internet connection is required.');await poll()});
$('pause').onclick=action(async()=>{await api('/api/control',{action:state.paused?'resume':'pause'});await poll()});
$('stop').onclick=action(async()=>{await api('/api/control',{action:'stop'});await poll()});
$('load').onclick=action(async()=>{await api('/api/load',{output:$('output').value});hasLoaded=false;await poll();switchView('review')});
$('openOutput').onclick=action(async()=>{await api('/api/open',{})});
$('shutdown').onclick=action(async()=>{await api('/api/shutdown',{});msg('Application closed. You can close this browser tab.');clearInterval(timer)});
function switchView(v){view=v;document.querySelectorAll('.view').forEach(x=>x.classList.toggle('hidden',x.id!==v));document.querySelectorAll('.navbtn').forEach(x=>x.classList.toggle('active',x.dataset.view===v));$('heading').textContent=v==='batch'?'Batch processing':'Review & export';$('subheading').textContent=v==='batch'?'Extract advertisement candidates directly from newspaper PDFs.':'Review the original crops and prepare an export.';if(v==='review'){refreshResults();refreshTraining();refreshReference()}}
document.querySelectorAll('.navbtn').forEach(b=>b.onclick=()=>switchView(b.dataset.view));
async function poll(){try{state=await api('/api/status');const e=state.event||{},s=state.summary||{};if(!$('output').value)$('output').value=state.output;let done=e.done??s.completed??0,max=e.total??s.pages??0,ads=e.ads??s.ads??0,elapsed=e.elapsed??s.elapsed_seconds??0;let percent=max?Math.round(done/max*100):0;
$('fileCount').textContent=e.files??s.files??inputs.length;$('pagesCount').innerHTML=done+' <em>/ '+max+'</em>';$('adsCount').textContent=ads;$('timeCount').textContent=secs(elapsed);$('workerLabel').textContent=(e.workers??s.workers)?(e.workers??s.workers)+' workers':'Ready to process';$('etaLabel').textContent=state.running&&done>0?'ETA ~ '+secs(elapsed/done*(max-done)):state.running?'Estimating…':'No active job';$('barFill').style.width=percent+'%';$('progressText').textContent=done+' of '+max+' pages';$('percent').textContent=percent+'%';$('statusPill').textContent=state.running?(state.cancelled?'Stopping':state.paused?'Paused':'Running'):e.type==='finish'?(s.cancelled?'Stopped':s.errors||s.unprocessed_pages?'Completed with errors':'Complete'):e.type==='error'?'Error':'Idle';$('statusText').textContent=e.file?e.file+' · Page '+e.page+' · '+(e.errors||0)+' errors':e.message||'Preparing batch…';$('backend').textContent=(e.backend??s.backend??'')+(s.note?' · '+s.note:'');$('start').disabled=state.running||state.reference_busy||!inputs.length;$('pause').disabled=!state.running||state.cancelled;$('pause').textContent=state.paused?'Resume':'Pause';$('stop').disabled=!state.running||state.cancelled;
$('errorsBtn').classList.toggle('hidden',!(s.errors>0));if(e.type==='finish'&&!hasLoaded){hasLoaded=true;msg('Batch '+(s.cancelled?'stopped':'finished')+': '+(s.successful_pages??s.completed??0)+' successful pages · '+(s.ads||0)+' candidate images · '+(s.errors||0)+' errors. '+(s.published_images??s.ads??0)+' images saved in output folder. Review uncertain crops if needed.');if(view==='review'){refreshResults();refreshReference()}}if(state.error)msg(state.error,true);if($('referenceDialog').open||state.reference_busy||referenceWasBusy)await refreshReference()
}catch(e){if(e.message!=='Failed to fetch')msg(e.message,true)}}
async function refreshResults(){try{const data=await api('/api/results?review='+encodeURIComponent(filter)+'&q='+encodeURIComponent($('search').value)+'&offset='+offset+'&limit=30');rows=data.items;total=data.total;const c=data.review_counts;$('countAll').textContent=c.pending+c.accepted+c.rejected;$('countPending').textContent=c.pending;$('countAccepted').textContent=c.accepted;$('countRejected').textContent=c.rejected;$('results').replaceChildren();if(!rows.length){$('results').textContent='No matching results.';$('results').classList.add('empty')}else{$('results').classList.remove('empty');rows.forEach(r=>{let div=document.createElement('div');div.className='resultrow'+(selected?.id===r.id?' selectedrow':'');let a=document.createElement('div');let h=document.createElement('strong');h.textContent=r.pdf.split(/[\\/]/).pop();let p=document.createElement('small');p.textContent='Page '+r.page+' · '+r.file+' · score '+Number(r.score).toFixed(2);a.append(h,p);let pill=document.createElement('span');pill.className='pill';pill.textContent=r.review||'pending';div.append(a,pill);div.onclick=()=>selectRow(r,div);$('results').append(div)})}$('pagination').textContent=total?(offset+1)+'–'+Math.min(offset+30,total)+' of '+total:'0 results';$('prev').disabled=offset===0;$('next').disabled=offset+30>=total}catch(e){msg(e.message,true)}}
let previewURL=null;async function selectRow(r,div){selected=r;document.querySelectorAll('.resultrow').forEach(x=>x.classList.remove('selectedrow'));div.classList.add('selectedrow');$('reviewState').textContent=r.review||'pending';$('cropInfo').textContent='Page '+r.page+' · '+r.width+' × '+r.height+' pixels · '+r.source+(r.duplicate_of?' · repeated image':'');$('visual').textContent='Loading preview…';$('accept').disabled=false;$('reject').disabled=false;$('source').disabled=false;try{const res=await fetch('/api/preview?id='+r.id,{headers:{'X-VM-Token':token}});if(!res.ok)throw Error('Could not load preview');const blob=await res.blob();if(selected?.id!==r.id)return;if(previewURL)URL.revokeObjectURL(previewURL);previewURL=URL.createObjectURL(blob);const im=document.createElement('img');im.src=previewURL;im.alt='Extracted advertisement candidate';$('visual').replaceChildren(im)}catch(e){$('visual').textContent=e.message}}
document.querySelectorAll('[data-filter]').forEach(b=>b.onclick=()=>{filter=b.dataset.filter;offset=0;document.querySelectorAll('[data-filter]').forEach(x=>x.classList.toggle('chosen',x===b));refreshResults()});
$('search').oninput=()=>{offset=0;refreshResults()};$('prev').onclick=()=>{offset=Math.max(0,offset-30);refreshResults()};$('next').onclick=()=>{offset+=30;refreshResults()};
async function review(status){if(!selected)return;await api('/api/review',{id:selected.id,status});selected.review=status;$('reviewState').textContent=status;await refreshResults()}
$('accept').onclick=action(()=>review('accepted'));$('reject').onclick=action(()=>review('rejected'));$('source').onclick=action(async()=>{if(selected)await api('/api/open',{id:selected.id})});
async function exportResults(acceptedOnly){if(!state.count)throw Error('There are no extracted images to export.');let choice=await api('/api/pick?kind=zip');if(!choice.value)return;let d=await api('/api/export',{destination:choice.value,accepted_only:acceptedOnly});msg('Export saved: '+d.path)}
$('exportAll').onclick=action(()=>exportResults(false));$('exportAccepted').onclick=action(()=>exportResults(true));
updateInputs();poll();const timer=setInterval(poll,700);
let sourceImage=null,cropRect=null,dragStart=null,loadedDoc=0,loadedPage=1,matchedQueue=false,referenceWasBusy=false;
const canvas=$('pageCanvas'),ctx=canvas.getContext('2d');
let pageInfo={items:[],checked:false};
function paintPage(){if(!sourceImage)return;ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(sourceImage,0,0,canvas.width,canvas.height);if($('showBoxes').checked){pageInfo.items.forEach((r,i)=>{let [x,y,w,h]=r.box_normalized;[x,y,w,h]=[x*canvas.width,y*canvas.height,w*canvas.width,h*canvas.height];const col={accepted:'#00896b',pending:r.historical_match?'#358cc5':'#d38b19',rejected:'#db394d'}[r.review]||'#d38b19';ctx.strokeStyle=col;ctx.lineWidth=3;ctx.strokeRect(x,y,w,h);ctx.fillStyle=col;ctx.fillRect(x,y,26,22);ctx.font='bold 15px Arial';ctx.fillStyle='white';ctx.fillText(i+1,x+5,y+16)})}if(cropRect){let [x,y,w,h]=cropRect;ctx.fillStyle='rgba(9,150,130,.18)';ctx.fillRect(x,y,w,h);ctx.strokeStyle='#008b75';ctx.lineWidth=3;ctx.strokeRect(x,y,w,h)}}
function xy(e){const r=canvas.getBoundingClientRect();return [Math.max(0,Math.min(canvas.width,(e.clientX-r.left)*canvas.width/r.width)),Math.max(0,Math.min(canvas.height,(e.clientY-r.top)*canvas.height/r.height))]}
canvas.onpointerdown=e=>{if(!sourceImage)return;canvas.setPointerCapture(e.pointerId);dragStart=xy(e);cropRect=null;paintPage()};
canvas.onpointermove=e=>{if(!dragStart)return;const [x,y]=xy(e);cropRect=[Math.min(x,dragStart[0]),Math.min(y,dragStart[1]),Math.abs(x-dragStart[0]),Math.abs(y-dragStart[1])];paintPage()};
canvas.onpointerup=e=>{dragStart=null;$('saveCrop').disabled=!(cropRect&&cropRect[2]>5&&cropRect[3]>5)};
async function loadPage(){loadedDoc=Number($('docSelect').value);loadedPage=Number($('pageNumber').value);const docs=state.summary.documents||[];if(loadedPage<1||loadedPage>docs[loadedDoc].pages)throw Error('Page number out of range.');let res=await fetch('/api/page?doc='+loadedDoc+'&page='+loadedPage,{headers:{'X-VM-Token':token}});if(!res.ok)throw Error('Could not open original page');let url=URL.createObjectURL(await res.blob());let im=new Image();im.src=url;await im.decode();URL.revokeObjectURL(url);sourceImage=im;canvas.width=im.width;canvas.height=im.height;cropRect=null;$('saveCrop').disabled=true;await refreshPageInfo()}
async function openReview(matched=false){$('pageInlineMessage').classList.add('hidden');matchedQueue=matched;let docs=state.summary?.documents||[];if(!docs.length)throw Error('Process or load a batch first.');$('docSelect').replaceChildren();docs.forEach((d,i)=>{let opt=document.createElement('option');opt.value=i;opt.textContent=d.pdf.split(/[\\/]/).pop()+' ('+d.pages+' pages)';$('docSelect').append(opt)});if(matched){let index=await api('/api/page-index?doc=-1&page=0&historical=1');if(!index.next)throw Error('No unreviewed matched pages remain. Review other pages too.');$('docSelect').value=index.next[0];$('pageNumber').value=index.next[1]}else if(selected){let idx=docs.findIndex(d=>d.pdf===selected.pdf);if(idx>=0)$('docSelect').value=idx;$('pageNumber').value=selected.page}else $('pageNumber').value=1;$('pageDialog').showModal();await loadPage()}
$('manualReview').onclick=action(()=>openReview(false));$('reviewMatched').onclick=action(()=>openReview(true));
$('docSelect').onchange=action(async()=>{$('pageNumber').value=1;await loadPage()});$('viewPage').onclick=action(loadPage);$('closePage').onclick=()=>$('pageDialog').close();
$('clearCrop').onclick=()=>{cropRect=null;paintPage();$('saveCrop').disabled=true};
$('saveCrop').onclick=action(async()=>{if(!cropRect)return;let [x,y,w,h]=cropRect;await api('/api/manual',{doc:loadedDoc,page:loadedPage,box:[x/canvas.width,y/canvas.height,w/canvas.width,h/canvas.height]});cropRect=null;$('saveCrop').disabled=true;await refreshPageInfo();await poll();await refreshResults();msg('Manual crop saved and marked accepted.')});

async function refreshPageInfo(){
 pageInfo=await api('/api/page-info?doc='+loadedDoc+'&page='+loadedPage);
 $('pageStatus').textContent='Page '+loadedPage+' of '+pageInfo.pages+' · '+pageInfo.items.length+' detected regions · '+(pageInfo.processed?'Processed':'Not processed')+' · '+(pageInfo.checked?'Reviewed':'Not reviewed');
 let index=await api('/api/page-index?doc='+loadedDoc+'&page='+loadedPage);$('pageStatus').textContent+=' · '+index.checked+'/'+index.total+' pages reviewed';$('nextUnchecked').disabled=!index.next;
 $('noAdsSave').disabled=!pageInfo.processed;$('finishSave').disabled=!pageInfo.processed;$('markPage').textContent=pageInfo.checked?'Undo reviewed mark':'Mark page reviewed';$('markPage').disabled=!pageInfo.processed;$('markNext').disabled=!pageInfo.processed;$('acceptRemaining').disabled=!pageInfo.processed||!pageInfo.items.some(r=>r.review==='pending');
 const el=$('pageItems');el.replaceChildren();
 if(!pageInfo.items.length){el.textContent='No candidates. Inspect the full page for missed advertisements.'}
 pageInfo.items.forEach((r,i)=>{
   const item=document.createElement('div');item.className='page-item'+(r.historical_match?' historical-item':'');const name=document.createElement('strong');name.textContent=(i+1)+'. '+r.review+' · score '+Number(r.score).toFixed(2);
   let buttons=document.createElement('div');buttons.className='actions';
   for(const [status,label] of [['accepted','Accept'],['rejected','Reject'],['pending','Reset']]){
      const b=document.createElement('button');b.className='btn secondary';b.textContent=label;b.disabled=r.review===status;b.onclick=action(async()=>{await api('/api/page-review',{doc:loadedDoc,page:loadedPage,id:r.id,status});await refreshPageInfo();await refreshResults()});buttons.append(b)
   }
   item.append(name);if(r.historical_match){const tag=document.createElement('p');tag.className='reference-tag';tag.textContent=(r.source==='historical'?'Historical-only suggestion':'Old crop + detector agree')+' · '+(100*r.historical_match.score).toFixed(0)+'% visual similarity (not ad confidence)';item.append(tag);if(r.historical_match.review_hint){const warning=document.createElement('p');warning.className='reference-tag';warning.style.color='#aa531d';warning.textContent=r.historical_match.review_hint;item.append(warning)}}item.append(buttons);el.append(item)
 });
 const docs=state.summary.documents||[];$('prevPage').disabled=loadedDoc===0&&loadedPage===1;$('nextPage').disabled=loadedDoc===docs.length-1&&loadedPage===pageInfo.pages;paintPage()
}
async function navigatePage(delta){const docs=state.summary.documents||[];let d=loadedDoc,p=loadedPage+delta;if(p<1){d--;if(d<0)return;p=docs[d].pages}if(p>docs[d].pages){d++;if(d>=docs.length)return;p=1}$('docSelect').value=d;$('pageNumber').value=p;await loadPage()}
$('prevPage').onclick=action(()=>navigatePage(-1));$('nextPage').onclick=action(()=>navigatePage(1));
$('showBoxes').onchange=paintPage;
$('markPage').onclick=action(async()=>{await api('/api/page-check',{doc:loadedDoc,page:loadedPage,checked:!pageInfo.checked});await refreshPageInfo()});
document.addEventListener('keydown',e=>{if(['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName))return;if($('pageDialog').open){if(e.key==='ArrowRight')$('nextPage').click();if(e.key==='ArrowLeft')$('prevPage').click();return}if(view==='review'&&selected){if(e.key.toLowerCase()==='a')$('accept').click();if(e.key.toLowerCase()==='r')$('reject').click()}});

$('exportLabels').onclick=action(async()=>{let d=await api('/api/export-labels',{});msg('Saved '+d.pages+' reviewed pages. Training library now has '+d.corpus.pages+' pages across '+d.corpus.pdfs+' PDFs.');await refreshTraining()});

async function nextReviewPage(historical=false){let index=await api('/api/page-index?doc='+loadedDoc+'&page='+loadedPage+(historical?'&historical=1':''));if(!index.next){if(historical)msg('All matched pages reviewed. Continue with diverse other pages, including no-ad pages.');return false}$('docSelect').value=index.next[0];$('pageNumber').value=index.next[1];await loadPage();return true}
$('nextUnchecked').onclick=action(async()=>{matchedQueue=false;await nextReviewPage(false)});
$('nextMatched').onclick=action(async()=>{matchedQueue=true;await nextReviewPage(true)});

$('zoomPage').onclick=()=>{const z=canvas.classList.toggle('zoomed');$('zoomPage').textContent=z?'Fit entire page':'Zoom detail'};

async function refreshTraining(){try{const d=await api('/api/training-status');$('activeModel').textContent=d.active_model;
 $('trainingStatus').textContent=d.pages+' reviewed pages · '+d.pdfs+' PDFs · '+d.ads+' labelled ads · '+d.negative_pages+' no-ad pages'+(d.pages<24||d.pdfs<4||d.ads<20?' · More reviewed pages required for training.':' · Ready for training checks.');
 const v=d.latest_validation;const el=$('validationStatus');el.classList.toggle('hidden',!v?.candidate_holdout?.iou50);if(v?.candidate_holdout?.iou50){const a=v.current_holdout.iou50,b=v.candidate_holdout.iou50,p=n=>(100*n).toFixed(1)+'%';el.textContent='Latest local held-out comparison: current precision '+p(a.precision)+', recall '+p(a.recall)+' → candidate precision '+p(b.precision)+', recall '+p(b.recall)+'. '+(v.promotion_passed?'Promotion criteria passed (activation requires confirmation).':'Promotion blocked to protect existing quality.')+' Test on a new day before treating these figures as production accuracy.'}
 }catch(e){$('trainingStatus').textContent=e.message}}
$('acceptRemaining').onclick=action(async()=>{if(!confirm('Have you inspected EVERY remaining pending crop on this page and confirmed each is a complete advertisement?'))return;await api('/api/page-accept-remaining',{doc:loadedDoc,page:loadedPage,confirmed:true});await refreshPageInfo();await refreshResults()});
$('markNext').onclick=action(async()=>{if(!pageInfo.checked)await api('/api/page-check',{doc:loadedDoc,page:loadedPage,checked:true});await refreshPageInfo();await nextReviewPage(matchedQueue)});
$('errorsBtn').onclick=action(async()=>{let d=await api('/api/errors');let el=$('errorItems');el.replaceChildren();for(const row of d.items){let p=document.createElement('p');p.textContent=row.pdf+' · Page '+row.page+': '+row.error;el.append(p)}if(!d.items.length)el.textContent='No reported processing errors.';if(d.total>d.items.length){let p=document.createElement('p');p.textContent='Showing first '+d.items.length+' of '+d.total+' errors.';el.append(p)}$('errorsDialog').showModal()});
$('closeErrors').onclick=()=> $('errorsDialog').close();

// Local historical import and one-click verified label saving.
$('referenceImport').onclick=action(async()=>{if(!state.summary?.documents?.length)throw Error('Process or load the corresponding original PDFs first.');$('referenceInlineMessage').classList.add('hidden');$('referenceDialog').showModal();await refreshReference()});
$('closeReference').onclick=()=> $('referenceDialog').close();
$('browseReferenceZip').onclick=action(async()=>{let r=await api('/api/pick?kind=historical');if(r.value)$('referencePath').value=r.value});
$('browseReferenceFolder').onclick=action(async()=>{let r=await api('/api/pick?kind=folder');if(r.value)$('referencePath').value=r.value});
$('startReference').onclick=action(async()=>{let path=$('referencePath').value.trim();if(!path)throw Error('Select the old output ZIP or folder.');await api('/api/reference-start',{path});await refreshReference()});
$('bundledReference').onclick=action(async()=>{await api('/api/reference-start',{bundled:true});await refreshReference()});
$('stopReference').onclick=action(async()=>{await api('/api/reference-stop',{});$('referenceProgress').textContent='Stopping matching…'});
async function refreshReference(){try{
 const d=await api('/api/reference-status');const wasBusy=referenceWasBusy;referenceWasBusy=d.busy;
 $('referenceImport').disabled=!d.loaded||d.busy||state.running;$('reviewMatched').disabled=!d.available_pages||d.busy||state.running;
 const busy=d.busy;
 $('startReference').disabled=busy;$('bundledReference').disabled=busy;$('browseReferenceZip').disabled=busy;$('browseReferenceFolder').disabled=busy;
 $('stopReference').classList.toggle('hidden',!busy||d.message==='Preparing candidate boxes for review');
 $('referenceBar').style.width=(d.total?Math.min(100,(d.done||0)/d.total*100):0)+'%';
 $('referenceProgress').textContent=busy?(d.message||'Matching')+' · '+(d.done||0)+'/'+(d.total||0)+' · '+(d.matched||0)+' locations found':d.state==='complete'?'Import complete':d.message||'Ready';
 $('referenceSummary').textContent=d.available_pages?d.available_pages+' page occurrences with historical matches. Click Review matched pages.':d.loaded?'No historical suggestions yet.':'Process or load a training batch first.';
 const completed=d.state==='complete';
 $('referenceDetails').textContent=completed?(d.bundled?'Supplied sample manifest':'Archive scanned')+': '+d.matched+' visual matches · '+d.added+' new pending suggestions · '+d.linked+' existing candidates linked · '+d.already_linked+' already linked · '+d.skipped_reviewed+' reviewed pages skipped (image count) · '+d.unavailable+' unavailable · '+d.failed+' failed. '+d.unmatched+' images did not have a confirmed source/location in the archive. No labels auto-accepted.':'';
 $('unmatchedDetails').classList.toggle('hidden',!completed||!d.details?.length);
 if(completed&&$('referenceDialog').open){const list=$('unmatchedItems');list.replaceChildren();for(const x of d.details||[]){const p=document.createElement('p');p.textContent=x.image+' — '+x.reason;list.append(p)}}
 if(wasBusy&&!busy){await refreshResults();await refreshTraining();if(d.state==='complete')msg('Historical suggestions ready. Inspect matched pages, correct missing ads and save.');else if(d.state==='error')msg(d.message,true)}
 }catch(e){$('referenceProgress').textContent=e.message}}
$('finishSave').onclick=action(async()=>{if(!confirm('Have you inspected the ENTIRE original page, rejected every incorrect crop, added every missed ad, and confirmed ALL remaining pending boxes are complete advertisements? This immediately saves this page to the private training library.'))return;
 $('finishSave').disabled=true;
 try{const r=await api('/api/page-finish',{doc:loadedDoc,page:loadedPage,confirmed:true});msg('Page saved. Training library: '+r.corpus.pages+' pages, '+r.corpus.ads+' ads.');await refreshPageInfo();await refreshTraining();await refreshResults();await nextReviewPage(matchedQueue)}finally{$('finishSave').disabled=!pageInfo.processed}
});

$('noAdsSave').onclick=action(async()=>{if(!confirm('Confirm this FULL page contains NO advertisements of any type. All crops on this page will be rejected and saved as a negative training example.'))return;
 $('noAdsSave').disabled=true;try{const r=await api('/api/page-finish',{doc:loadedDoc,page:loadedPage,confirmed:true,no_ads:true});msg('No-ad page saved. Training library: '+r.corpus.pages+' pages.');await refreshPageInfo();await refreshTraining();await refreshResults();await nextReviewPage(matchedQueue)}finally{$('noAdsSave').disabled=!pageInfo.processed}
});
