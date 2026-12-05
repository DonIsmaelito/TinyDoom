'use strict';
const $ = id => document.getElementById(id);
const draftKey = 'tinydoom-paper-draft:' + location.origin;
let state, edits = {}, field, sourceDraft = null, busy = false, conflict = false;
const original = b => b.parts.map((part, i) => 'raw' in part ? i : part.text);
const dirty = () => Object.keys(edits).length > 0 || sourceDraft !== null;
const label = b => b.parts.map(part => part.text).join('');
function serialize(node, out = []) {
  for (const child of node.childNodes) {
    if (child.nodeType === Node.TEXT_NODE) {
      const value = child.textContent.replaceAll('\u00a0',' ');
      if (typeof out.at(-1) === 'string') out[out.length-1] += value;
      else if (value) out.push(value);
    } else if (child.dataset?.token !== undefined) {
      out.push(Number(child.dataset.token));
    } else if (child.nodeName === 'BR') out.push('\n');
    else {
      if (child.nodeName === 'DIV' && out.length) out.push('\n');
      serialize(child, out);
    }
  }
  return out;
}
function storeDraft() {
  if (!state) return;
  if (dirty()) localStorage.setItem(draftKey,JSON.stringify({
    revision:state.revision,edits,sourceDraft,copyText:draftText()
  }));
  else localStorage.removeItem(draftKey);
}
function status(message) {
  $('status').textContent = message || (dirty() ? 'Unsaved edits' : 'Saved locally');
  $('render').disabled = !state || busy || conflict;
  $('source').disabled = !state || busy;
  $('sourceRender').disabled = busy || conflict;
}
function notice(message = '', clash = false) {
  $('notice').hidden = !message;
  $('notice').querySelector('span').textContent = message;
  $('copy').hidden = $('reload').hidden = !clash;
}
async function request(url, options) {
  const r = await fetch(url, options);
  const data = await r.json();
  if (!r.ok) throw Object.assign(new Error(data.error || 'Request failed'), {code:r.status});
  return data;
}
function drawHit(hit, id) {
  const draft = edits[id];
  hit.classList.toggle('dirty',Boolean(draft));
  hit.textContent = draft ? draft.map(x => typeof x === 'number' ? state.blocks[id].parts[x].text : x).join('') : '';
}
function capture() {
  if (!field) return;
  const {el, id} = field;
  const parts = serialize(el);
  if (JSON.stringify(parts) === JSON.stringify(original(state.blocks[id]))) delete edits[id];
  else edits[id] = parts;
  document.querySelectorAll('.hit[data-id="'+id+'"]').forEach(hit => drawHit(hit,id));
  storeDraft();
  status();
}
function closeField() {
  if (!field) return;
  capture();
  field.el.remove();
  field = null;
}
function beginEdit(hit, id, event) {
  if (busy || conflict) return;
  if (sourceDraft !== null) { openSource(); return; }
  closeField();
  const block = state.blocks[id], el = document.createElement('div');
  el.className = 'edit';
  el.contentEditable = 'true';
  el.setAttribute('role','textbox');
  el.setAttribute('aria-label','Edit passage');
  el.setAttribute('aria-multiline','true');
  el.style.left = hit.style.left;
  el.style.top = hit.style.top;
  el.style.width = hit.style.width;
  el.style.minHeight = hit.offsetHeight+'px';
  for (const part of edits[id] || original(block)) {
    if (typeof part === 'string') el.append(document.createTextNode(part));
    else {
      const tok = document.createElement('span'), item=block.parts[part];
      tok.dataset.token = part;
      tok.contentEditable = 'false';
      tok.textContent = item.text;
      if (item.raw === '~') tok.dataset.quiet = '';
      tok.title = item.raw;
      el.append(tok);
    }
  }
  hit.parentNode.append(el);
  field = {id,el};
  el.focus({preventScroll:true});
  if (event?.clientX && document.caretRangeFromPoint) {
    const range = document.caretRangeFromPoint(event.clientX,event.clientY);
    if (range && el.contains(range.startContainer)) {
      const selection = getSelection(); selection.removeAllRanges(); selection.addRange(range);
    }
  }
  el.addEventListener('input',capture);
  el.addEventListener('paste',e=>{
    e.preventDefault(); document.execCommand('insertText',false,e.clipboardData.getData('text/plain'));
  });
  el.addEventListener('keydown',e=>{
    if (e.key === 'Escape') { closeField(); hit.focus({preventScroll:true}); }
  });
}
function zoom() {
  const z = Number($('zoom').value), span = $('sheets').clientWidth - 3;
  for (const page of document.querySelectorAll('.sheet')) {
    page.style.width = Math.round(Math.min(820,span)*z)+'px';
  }
}
function paint(data) {
  field?.el.remove(); field = null; state = data;
  $('sheets').replaceChildren(); $('outline').replaceChildren();
  const locations = new Map();
  data.pages.forEach((page,p)=>{
    const sheet = document.createElement('section');
    sheet.className = 'sheet';
    sheet.setAttribute('aria-label','Page '+(p+1));
    sheet.style.aspectRatio = page.width+' / '+page.height;
    const img = new Image();
    img.alt = 'Typeset manuscript, page '+(p+1);
    img.src = '/pages/'+(p+1)+'.png?v='+data.revision;
    sheet.append(img);
    for (const region of page.regions) {
      const [x,y,r,d] = region.box, hit = document.createElement('button');
      hit.className = 'hit'; hit.dataset.id = region.id;
      hit.setAttribute('aria-label','Edit '+label(data.blocks[region.id]).slice(0,85));
      Object.assign(hit.style,{left:100*x/page.width+'%',top:100*y/page.height+'%',
        width:100*(r-x)/page.width+'%',height:100*(d-y)/page.height+'%'});
      drawHit(hit,region.id);
      hit.onclick = e=>beginEdit(hit,region.id,e);
      sheet.append(hit);
      if (!locations.has(region.id)) locations.set(region.id,hit);
    }
    $('sheets').append(sheet);
  });
  function link(title, target) {
    if (!target) return;
    const btn = document.createElement('button'); btn.textContent=title;
    btn.onclick=()=>{
      closeField(); target.scrollIntoView({block:'center', behavior:'smooth'});
      $('outline').querySelector('.active')?.classList.remove('active'); btn.classList.add('active');
      target.focus({preventScroll:true});
    };
    $('outline').append(btn);
  }
  let abstract = true;
  data.blocks.forEach((b,i)=>{
    if (b.kind === 'prose' && abstract) { link('Abstract',locations.get(i)); abstract=false; }
    if (b.kind.startsWith('section')) link(label(b),locations.get(i));
  });
  $('stats').textContent = data.pages.length+' pages · ~'+data.words.toLocaleString()+' prose words';
  zoom(); status();
}
function openSource() {
  closeField();
  if (Object.keys(edits).length) { notice('Save & render your passage edits before opening the full source.'); return; }
  $('sourceText').value = sourceDraft ?? state.source;
  $('sourceStatus').textContent = '';
  $('sourceDialog').showModal();
}
$('source').onclick = openSource;
$('closeSource').onclick = ()=>$('sourceDialog').close();
$('sourceText').oninput = ()=>{
  sourceDraft = $('sourceText').value === state.source ? null : $('sourceText').value;
  storeDraft(); status(); $('sourceStatus').textContent = dirty() ? 'Unsaved edits' : '';
};
async function save() {
  if (busy || conflict || !state) return;
  closeField(); busy=true; notice(); status('Rendering…');
  $('sourceStatus').textContent='Rendering…'; $('sourceText').readOnly = true;
  try {
    const body = {revision:state.revision};
    if (sourceDraft === null) body.edits=edits; else body.source=sourceDraft;
    const data = await request('/api/render',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    edits={}; sourceDraft=null; localStorage.removeItem(draftKey);
    $('sourceDialog').close(); paint(data);
  } catch (e) {
    conflict = e.code===409;
    if (conflict) $('sourceDialog').close();
    notice(e.message,conflict); $('sourceStatus').textContent=e.message;
  } finally {
    busy=false; $('sourceText').readOnly=false; status(conflict?'New version on disk':null);
  }
}
$('render').onclick=$('sourceRender').onclick=save;
$('zoom').onchange=zoom; window.addEventListener('resize',zoom);
document.addEventListener('keydown',e=>{
  if ((e.metaKey||e.ctrlKey) && (e.key==='Enter'||e.key==='s')) { e.preventDefault(); save(); }
});
document.addEventListener('pointerdown',e=>{
  if (field && !field.el.contains(e.target) && !e.target.closest('.hit')) closeField();
});
function draftText() {
  return sourceDraft ?? Object.entries(edits).map(([id,parts])=>parts.map(p=>
    typeof p==='string'?p:state.blocks[id]?.parts[p]?.text ?? '').join('')).join('\n\n');
}
$('copy').onclick=async()=>{
  await navigator.clipboard.writeText(draftText());
  notice('Draft copied. Load the latest version to continue.',true);
};
$('reload').onclick=async()=>{
  if (dirty() && !confirm('Load the saved paper and discard your unsaved local draft?')) return;
  localStorage.removeItem(draftKey); location.reload();
};
async function start() {
  try {
    const data=await request('/api/state');
    const draft=JSON.parse(localStorage.getItem(draftKey)||'null');
    if (draft && draft.revision === data.revision) {
      edits=draft.edits; sourceDraft=draft.sourceDraft;
    } else if (draft) {
      sourceDraft=draft.copyText || JSON.stringify(draft,null,2);
      conflict=true; notice('A local draft belongs to an earlier version. Copy it before loading the saved paper.',true);
    }
    paint(data);
    if (sourceDraft!==null && !conflict) openSource();
  } catch(e) { notice(e.message); status('Could not load paper'); }
}
async function poll() {
  if (!state || busy || conflict || document.hidden) return;
  try {
    const {revision}=await request('/api/revision');
    if (revision===state.revision || busy) return;
    if (dirty()) {
      conflict=true; notice('The shared manuscript changed while you were editing. Copy your draft before loading the latest version.',true); status('New version on disk'); return;
    }
    busy=true; status('Refreshing…');
    try {
      const data=await request('/api/state');
      if (!dirty()) { paint(data); notice(); if ($('sourceDialog').open) $('sourceText').value=data.source; }
    } finally { busy=false; status(); }
  } catch(e) { notice('Could not refresh the paper. '+e.message); }
}
start(); setInterval(poll,3500);
