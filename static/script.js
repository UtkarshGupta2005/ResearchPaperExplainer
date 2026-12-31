const API = 'http://localhost:8000';
const $ = id => document.getElementById(id);
const messagesEl=$('messages'), emptyState=$('empty-state'), questionEl=$('question');
const keys=['llm-model','embed-model','chunk-size','chunk-overlap'];
let chats=[], active=null, busy=false, ready=false, db;
const settings=()=>Object.fromEntries(keys.map(k=>[k,$(k).value]));
function toast(msg,type='') { 
  $('toast').textContent=msg; 
  $('toast').className='toast show '+type; 
  setTimeout(()=>$('toast').className='toast',3000); 
}
function status(label,state='') {
  $('status-label').textContent=label; 
  $('status-dot').className='status-dot '+state; 
}
function controls() { 
  for(const id of ['attach-btn','new-chat','reset-btn','clear-memory-btn']) $(id).disabled=busy; 
  $('send-btn').disabled=busy||!ready; $('chat-list').querySelectorAll('button').forEach(b=>b.disabled=busy); 
  keys.forEach(k=>$(k).disabled=busy||ready); 
}
function lock(v) {
  busy=v;
  controls();
}
function openDB() {
  return new Promise((resolve,reject)=>{const r=indexedDB.open('PaperMindHistory',1);
  r.onupgradeneeded=()=>r.result.createObjectStore('state');
  r.onsuccess=()=>resolve(r.result);
  r.onerror=()=>reject(r.error); });
}

function read() { 
  return new Promise((resolve,reject)=>{const r=db.transaction('state').objectStore('state').get('chats');
  r.onsuccess=()=>resolve(r.result);
  r.onerror=()=>reject(r.error); }); 
}
async function save() {
  try { 
    await new Promise((resolve,reject)=>{const t=db.transaction('state','readwrite');
    t.objectStore('state').put({chats,activeId:active?.id},'chats');
    t.oncomplete=resolve;t.onerror=()=>reject(t.error);
    t.onabort=()=>reject(t.error);});
  } 
  
  catch(e) {
    toast('History could not be saved to browser storage','error');
  }
}
function fresh() { 
  return { 
    id:crypto.randomUUID?.()||Date.now().toString(36)+'-'+Math.random().toString(36).slice(2),title:'New chat',messages:[],file:null,config:settings(),updated:Date.now() 
  };
}
function renderHistory() { 
  const list=$('chat-list');
  list.replaceChildren();
  for(const c of [...chats].sort((a,b)=>b.updated-a.updated)) { 
    const row=document.createElement('div');
    row.className='chat-item'+(c===active?' active':'');
    const b=document.createElement('button');
    b.className='chat-title';
    b.textContent=c.title;
    b.title=c.title;
    b.onclick=()=>switchChat(c);
    const del=document.createElement('button');
    del.className='chat-delete';
    del.textContent='×';
    del.title='Delete chat';
    del.setAttribute('aria-label','Delete '+c.title);
    del.onclick=async()=>{if(busy||!confirm('Delete this chat and its saved PDF?')) 
      return;
      chats=chats.filter(x=>x!==c);
      if(active===c) 
        await switchChat(fresh());
      else { 
        renderHistory();
        await save(); 
      }
    };
    row.append(b,del);
    list.append(row); 
  } controls(); 
}
function escapeHTML(s) { 
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); 
}
function markdown(s) { 
  return escapeHTML(s).replace(/\*\*(.+?)\*\*/g,'<strong>$1</strong>').replace(/\*(.+?)\*/g,'<em>$1</em>').replace(/`(.+?)`/g,'<code>$1</code>').replace(/\n/g,'<br>'); 
}
function message(role,text) { 
  emptyState.style.display='none';
  const wrap=document.createElement('div');
  wrap.className='message '+role;
  const av=document.createElement('div');
  av.className='avatar '+(role==='user'?'usr':'ai');
  av.textContent=role==='user'?'👤':'P';
  const b=document.createElement('div');
  b.className='bubble';
  if(role==='user')
    b.textContent=text;
  else 
    b.innerHTML=markdown(text);
  wrap.append(av,b);
  messagesEl.append(wrap);
  messagesEl.scrollTop=messagesEl.scrollHeight;
  return b;
}
function render() { 
  messagesEl.replaceChildren(emptyState);
  emptyState.style.display='';
  for(const m of active.messages)
    message(m.role,m.text);
  $('doc-card').classList.toggle('visible',!!active.file);
  $('doc-name').textContent=active.file?.name||'';
  $('doc-meta').textContent=active.file?'Saved PDF':''; 
  $('memory-badge').style.display='none';renderHistory();
}
async function request(path,opts) { 
  const r=await fetch(API+path,opts);
  if(!r.ok) { 
    let detail;
    try { 
      detail=(await r.json()).detail;
    } 
    catch{} 
    throw new Error(typeof detail==='string'?detail:`Request failed (${r.status})`);
  }
  return r;
}
async function resetServer() { 
  await request('/reset',{method:'DELETE'});
  await request('/memory',{method:'DELETE'});
}
async function index(file,config) { 
  ready=false;
  status('Indexing document…','loading');
  $('progress-wrap').classList.add('visible');
  $('progress-bar').style.width='0%';
  let pct=0;
  const timer=setInterval(()=>{$('progress-bar').style.width=(pct=Math.min(88,pct+4))+'%';},300);
  try { 
    const form=new FormData();
    form.append('file',file,file.name);
    for(const k of keys)
      form.append(k.replaceAll('-','_'),config[k]);
    const d=await (await request('/upload',{method:'POST',body:form})).json();
    ready=true;
    status(d.pdf_name||file.name,'ready');
    $('doc-meta').textContent=`${d.pages} pages · ${d.chunks} chunks`; 
  }
  finally { 
    clearInterval(timer);
    $('progress-wrap').classList.remove('visible');
  }
}
async function switchChat(c) { 
  if(busy||c===active)
    return;
  lock(true);
  ready=false;
  active=c;
  for(const k of keys) { 
    $(k).value=c.config[k];
    if($(k+'-val')) 
      $(k+'-val').textContent=$(k).value;
    } 
    questionEl.value='';
    render();
    status('Restoring chat…','loading');
    try { 
      await resetServer();
      if(c.file) { 
        await index(c.file,c.config);
        if(c.messages.length) 
          toast('Chat restored. Previous model memory is not restored.');
        }
        else 
          status('No document loaded');
        }
    catch(e) { 
      status('Document not ready');
      toast(e.message,'error');
    }
      finally { 
        await save();
        lock(false);
  }
}
async function upload(file) { 
  if(busy||!file)
    return;
  if(!/\.pdf$/i.test(file.name)) { 
    toast('Only PDF files supported','error');
    return;
  } 
  lock(true);
  ready=false;
  try { 
    if(active.file||active.messages.length) { 
      active=fresh();
      render();
    }
    active.config=settings();
    await resetServer();
    await index(file,active.config);
    active.file=file;
    active.title=file.name.replace(/\.pdf$/i,'');
    active.updated=Date.now();
    if(!chats.includes(active))
      chats.push(active);
    render();
    await save();
    toast('PDF indexed','success');
  }
  catch(e) {
    status('Upload failed');
    toast(e.message,'error'); 
  }
  finally { 
    lock(false); 
  }
}

async function send(text) { 
  if(busy||!ready||!text.trim())
    return;
  lock(true);
  if(!active.messages.length)
    active.title=text.trim().slice(0,70);
  active.messages.push({role:'user',text});
  active.updated=Date.now();
  renderHistory();
  message('user',text);
  await save();
  const b=message('ai','');
  b.innerHTML='<div class="typing-dots"><span></span><span></span><span></span></div>';
  let full=''; 
  try { 
    const r=await request('/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:text})});
    const reader=r.body.getReader(),decoder=new TextDecoder();
    while(true) { const {done,value}=await reader.read(); 
    if(done)
      break;
    full+=decoder.decode(value,{stream:true});
    b.innerHTML=markdown(full)+'<span class="cursor"></span>';
    messagesEl.scrollTop=messagesEl.scrollHeight; 
  } 
  full+=decoder.decode();
  b.innerHTML=markdown(full||'No response received.');
}
catch(e) { 
  full+=(full?'\n\n':'')+'Error: '+e.message;
  b.textContent=full;
}
finally { 
  active.messages.push({role:'ai',text:full||'No response received.'});
  await save();
  lock(false);
  questionEl.focus();
}
}
function submit() { 
  if(busy||!ready)
    return;
  const q=questionEl.value.trim();
  if(q) { 
    questionEl.value='';
    questionEl.style.height='auto';send(q);
  }
}
function useChip(el) { 
  if(!ready) { 
    toast('Attach a PDF first','error');
    return;
  }
  send(el.textContent);
}
$('attach-btn').onclick=()=>$('file-input').click();
$('file-input').onchange=e=>{ 
  const f=e.target.files[0];
  e.target.value='';
  upload(f);
};
$('drop-zone').ondragover=e=>{ 
  e.preventDefault();
  if(!busy)
    $('drop-zone').classList.add('drag-over');
  };
$('drop-zone').ondragleave=()=>$('drop-zone').classList.remove('drag-over');
$('drop-zone').ondrop=e=>{ 
  e.preventDefault();
  $('drop-zone').classList.remove('drag-over');
  upload(e.dataTransfer.files[0]);
};
$('new-chat').onclick=()=>switchChat(fresh());
$('reset-btn').onclick=()=>switchChat(fresh());
$('clear-memory-btn').onclick=async()=>{ 
  if(busy)
    return;
  lock(true);
  try { 
    await request('/memory',{method:'DELETE'});
    $('memory-badge').style.display='none';
    toast('Model memory cleared; saved chat retained');
  }
  catch(e) { 
    toast(e.message,'error');
  }
  finally { 
    lock(false);
  }};
$('send-btn').onclick=submit;
questionEl.onkeydown=e=>{ 
  if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing) { 
    e.preventDefault();
    submit();
  }};
questionEl.oninput=()=>{ 
  questionEl.style.height='auto';
  questionEl.style.height=Math.min(questionEl.scrollHeight,120)+'px';
};
(
  async()=>{lock(true);
  let saved;
  try { 
    db=await openDB();
    saved=await read();
    chats=saved?.chats||[];
  }
  catch(e) { 
    toast('Browser storage unavailable','error');
  }
  lock(false);
  await switchChat(chats.find(c=>c.id===saved?.activeId)||fresh());
})
();