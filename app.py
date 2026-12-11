"""
ClipNotes — turn a YouTube video into chapters, notes and answers.
Streamlit + Groq + youtube-transcript-api

Setup:
    pip install -r requirements.txt
    add  GROQ_API_KEY = "gsk_..."  to  .streamlit/secrets.toml
    streamlit run app.py
"""

import html
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import streamlit as st
import streamlit.components.v1 as components
from groq import Groq
from youtube_transcript_api import YouTubeTranscriptApi

# ══════════════════════════════════════════════════════════════
# 1. SETTINGS
# ══════════════════════════════════════════════════════════════
st.set_page_config(page_title="ClipNotes", page_icon="🎞️", layout="wide", initial_sidebar_state="expanded")

PREFERRED_MODELS = [
    "llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-20b", "openai/gpt-oss-120b",
    "qwen/qwen3-32b", "gemma2-9b-it",
]
NOT_CHAT = ("whisper", "guard", "tts", "orpheus", "playai", "embed", "safeguard", "distil", "compound", "allam")

DETAIL = {
    "Brief": "Summary: 3-4 sentences. Key points: 4-5 bullets.",
    "Standard": "Summary: 5-7 sentences. Key points: 6-8 bullets.",
    "Detailed": "Summary: 8-12 sentences. Key points: 9-12 bullets with supporting detail.",
}
COLORS = ["#FF6B6B", "#FFB547", "#2EC4B6", "#4DA3FF", "#9B7BFF"]   # coral, amber, teal, sky, violet
PLAYHEAD = "#FF5A36"
MATERIAL_CAP = 14000


class UserError(Exception):
    """An error whose message is already friendly enough to show as-is."""


# ══════════════════════════════════════════════════════════════
# 2. PAGE STYLE (dark only — one polished look instead of two average ones)
# ══════════════════════════════════════════════════════════════
PAGE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@500&display=swap');
:root{ --bg:#12151B; --panel:#1A1F29; --line:#2B3342; --text:#EDF0F6; --muted:#9AA5B8; --play:#FF5A36; }

html, body, [class*="css"], .stApp { font-family:'IBM Plex Sans',sans-serif; }
.stApp { background:radial-gradient(900px 420px at 80% -8%, #2a2f5a55, transparent 60%), var(--bg); color:var(--text); }
.stApp p, .stApp li, .stApp label, .stApp span, .stApp small { color:var(--text); }
header[data-testid="stHeader"] { background:transparent; }
[data-testid="stAppDeployButton"], #MainMenu, footer { display:none; }
.block-container { padding-top:1.6rem; max-width:1180px; }
h1,h2,h3,h4 { font-family:'Bricolage Grotesque',sans-serif!important; color:var(--text)!important; letter-spacing:-0.015em; }
section[data-testid="stSidebar"] { background:var(--panel); border-right:1px solid var(--line); }

/* Hero (plays once on load) */
.hero { padding:.6rem 0 1.4rem 0; }
.hero-bar { position:relative; display:flex; gap:4px; height:3.2rem; max-width:34rem; margin-bottom:1.5rem; }
.hero-bar i { display:block; flex:var(--w); background:var(--c); border-radius:7px; transform-origin:left center;
  animation:grow .8s cubic-bezier(.2,.8,.2,1) backwards; animation-delay:calc(var(--d) * 130ms); }
.hero-bar .sweep { position:absolute; top:-10px; bottom:-10px; width:3px; background:var(--play); border-radius:2px;
  animation:sweep 1.25s cubic-bezier(.45,0,.2,1) forwards; }
.hero-bar .sweep::before { content:""; position:absolute; top:-2px; left:-5px; border:6px solid transparent; border-top-color:var(--play); }
@keyframes grow { from { transform:scaleX(0); opacity:0; } }
@keyframes sweep { 0%{ left:0; opacity:1; } 88%{ opacity:1; } 100%{ left:100%; opacity:0; } }
.hero h1 { font-size:clamp(2.3rem,5.4vw,4rem); font-weight:800; line-height:1.02; margin:0; max-width:15ch; }
.hero p { color:var(--muted)!important; font-size:1.12rem; line-height:1.6; max-width:56ch; margin:.9rem 0 0 0; }
.brand { display:flex; align-items:center; gap:.9rem; margin-bottom:.8rem; }
.brand h1 { font-size:1.9rem; font-weight:800; margin:0; }
.brand .mini { display:flex; gap:3px; height:.8rem; width:5.5rem; }
.brand .mini i { display:block; height:100%; border-radius:3px; flex:var(--w); background:var(--c); }

/* Input slate */
.st-key-slate { background:var(--panel); border:1px solid var(--line); border-radius:16px; padding:1rem 1.2rem .6rem; margin-bottom:1.4rem; }
[data-testid="stForm"] { border:0!important; padding:0!important; }
.stTextInput input, .stTextArea textarea, div[data-baseweb="select"] > div {
  background:#12151B!important; color:var(--text)!important; border:1.5px solid var(--line)!important; border-radius:10px!important; }
.stTextInput input { min-height:2.9rem; font-size:1.02rem; }
.stTextInput input:focus, .stTextArea textarea:focus { border-color:var(--play)!important; box-shadow:0 0 0 3px #FF5A3633!important; }

/* Buttons */
.stButton>button, .stDownloadButton>button, [data-testid="stFormSubmitButton"]>button {
  min-height:2.9rem; border-radius:10px; font-weight:600; background:var(--panel); color:var(--text); border:1.5px solid var(--line);
  transition:transform .15s ease, border-color .15s ease, background .15s ease; }
.stButton>button:hover, .stDownloadButton>button:hover { border-color:var(--play); color:var(--text); }
.stButton>button:active, [data-testid="stFormSubmitButton"]>button:active { transform:scale(.97); }
[data-testid="stFormSubmitButton"]>button[kind="primary"], .stButton>button[kind="primary"] { background:var(--play); color:#14161C; border-color:var(--play); }
[data-testid="stFormSubmitButton"]>button[kind="primary"]:hover { background:#FF7A5C; color:#14161C; border-color:#FF7A5C; }
button:focus-visible { outline:3px solid var(--play)!important; outline-offset:2px; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap:.3rem; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"] { color:var(--muted); font-weight:600; padding:.6rem .9rem; transition:color .2s; }
.stTabs [aria-selected="true"] { color:var(--text)!important; }
.stTabs [data-baseweb="tab-highlight"] { background:var(--play)!important; }
.stExpander { border:1px solid var(--line)!important; border-radius:12px!important; background:var(--panel); }

/* Chips */
.chips { display:flex; flex-wrap:wrap; gap:.5rem; margin:.2rem 0 1rem 0; }
.chip { border:1px solid var(--line); background:var(--panel); border-radius:999px; padding:.3rem .85rem; font-size:.9rem; color:var(--muted); }
.chip b { color:var(--text); font-weight:600; }

/* Setup card */
.setup { border:1.5px dashed var(--play); border-radius:14px; padding:1.1rem 1.3rem; background:#FF5A3610; margin-bottom:1.2rem; }
.setup h3 { margin:0 0 .5rem 0; font-size:1.25rem; }
.setup ol { margin:.2rem 0 .4rem 1.1rem; padding:0; line-height:1.8; }

/* Chat */
div[data-testid="stChatMessage"] { background:var(--panel); border:1px solid var(--line); border-radius:12px; }
.ask-title { display:flex; align-items:center; gap:.7rem; margin:1.8rem 0 .4rem 0; }
.ask-title h3 { margin:0; }
.ask-title span { flex:1; height:2px; background:linear-gradient(90deg,var(--play),transparent); border-radius:2px; }

/* Empty-state steps */
.how { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:.9rem; margin-top:.4rem; }
.how div { border-top:3px solid var(--c); padding:.7rem .1rem 0; color:var(--muted); line-height:1.55; }
.how b { display:block; color:var(--text); font-family:'Bricolage Grotesque',sans-serif; font-size:1.1rem; margin-bottom:.2rem; }

/* Film-reel loader */
.reel { background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:1.1rem 1.2rem; margin-bottom:1rem; }
.film { position:relative; height:46px; border-radius:6px; background-color:#0B0D11; overflow:hidden;
  background-image:linear-gradient(90deg,#FF6B6B 0 20%,#FFB547 20% 40%,#2EC4B6 40% 60%,#4DA3FF 60% 80%,#9B7BFF 80% 100%);
  background-size:100% 26px; background-repeat:no-repeat; background-position:0 10px; }
.film::before, .film::after { content:""; position:absolute; left:0; right:0; height:6px;
  background:repeating-linear-gradient(90deg,#EDF0F6 0 10px,transparent 10px 20px); animation:roll 1s linear infinite; }
.film::before { top:2px; } .film::after { bottom:2px; }
@keyframes roll { from{ background-position:0 0; } to{ background-position:-20px 0; } }
.reel ol { list-style:none; display:flex; gap:1.3rem; flex-wrap:wrap; padding:0; margin:.9rem 0 .3rem 0; }
.reel li { color:var(--muted); font-weight:500; }
.reel li.active { color:var(--text); font-weight:600; }
.reel li.active::before { content:"● "; color:var(--play); }
.reel li.done::before { content:"✓ "; color:#2EC4B6; }
.reel .note { color:var(--muted)!important; margin:0; font-size:.95rem; }

@media (prefers-reduced-motion: reduce) { * { animation:none!important; transition:none!important; } }
</style>
"""
st.markdown(PAGE_CSS, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# 3. THE VIEWER (custom HTML + JS: timeline, playhead, tabs, transitions)
# ══════════════════════════════════════════════════════════════
VIEWER_HTML = r"""
<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@500&display=swap');
:root{ --bg:#12151B; --panel:#1A1F29; --line:#2B3342; --text:#EDF0F6; --muted:#9AA5B8; --play:#FF5A36; --ease:cubic-bezier(.2,.8,.2,1); }
*{ box-sizing:border-box; }
html,body{ margin:0; background:transparent; color:var(--text); font-family:'IBM Plex Sans',sans-serif; }
button{ font:inherit; color:inherit; }
.app{ display:grid; grid-template-columns:minmax(0,1.12fr) minmax(0,1fr); gap:1.5rem; padding:4px 2px 14px; }
@media (max-width:840px){ .app{ grid-template-columns:1fr; } }

/* Monitor */
.monitor{ background:#07080B; border:1px solid var(--line); border-radius:16px; padding:10px; box-shadow:0 24px 50px -28px #000; }
.screen{ position:relative; aspect-ratio:16/9; border-radius:9px; overflow:hidden; background:#000; }
.screen iframe{ position:absolute; inset:0; width:100%; height:100%; border:0; }
.screen .none{ position:absolute; inset:0; display:grid; place-items:center; text-align:center; color:var(--muted); padding:1rem;
  background:repeating-linear-gradient(90deg,#0d1016 0 38px,#10141b 38px 76px); }
.screen .none b{ display:block; color:var(--text); font:800 1.4rem 'Bricolage Grotesque',sans-serif; margin-bottom:.2rem; }
.readout{ display:flex; align-items:baseline; gap:.6rem; padding:.6rem .35rem .15rem; font-family:'IBM Plex Mono',monospace; flex-wrap:wrap; }
#tc{ font-size:1.55rem; color:var(--play); min-width:5.2ch; }
.of{ color:var(--muted); font-size:.85rem; }
.now{ margin-left:auto; font:600 1rem 'Bricolage Grotesque',sans-serif; color:var(--text); text-align:right; max-width:60%; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.yt{ display:block; padding:.1rem .35rem .35rem; font-size:.82rem; color:var(--muted); text-decoration:none; }
.yt:hover{ color:var(--text); text-decoration:underline; }
.yt[hidden]{ display:none; }

/* Timeline */
.timeline{ position:relative; margin-top:1.2rem; padding-top:14px; }
.track{ display:flex; gap:3px; height:58px; }
.seg{ border:0; border-radius:8px; color:#12141A; cursor:pointer; display:flex; align-items:flex-end; gap:.45rem; padding:.4rem .55rem; overflow:hidden;
  font:600 .85rem 'IBM Plex Mono',monospace; opacity:.6; transform:scaleY(.84); transform-origin:bottom; min-width:0;
  transition:opacity .25s ease, transform .35s var(--ease); animation:rise .7s var(--ease) backwards; animation-delay:calc(var(--i) * 80ms); }
.seg:hover{ opacity:.92; }
.seg[aria-selected="true"]{ opacity:1; transform:scaleY(1); }
.seg:focus-visible{ outline:3px solid var(--text); outline-offset:2px; }
.seg .t{ display:none; font:600 .78rem 'IBM Plex Sans',sans-serif; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.seg.wide .t{ display:block; }
@keyframes rise{ from{ opacity:0; transform:scaleY(.15); } }
.playhead{ position:absolute; top:0; bottom:-8px; left:0; width:2px; background:var(--play); pointer-events:none; border-radius:2px;
  transition:transform .6s var(--ease); }
.playhead::before{ content:""; position:absolute; top:0; left:-5px; border:6px solid transparent; border-top-color:var(--play); }
.ticks{ display:flex; justify-content:space-between; font:500 .75rem 'IBM Plex Mono',monospace; color:var(--muted); margin-top:.7rem; }

/* Chapter card */
.card{ margin-top:1rem; background:var(--panel); border:1px solid var(--line); border-left:6px solid var(--c,#4DA3FF); border-radius:12px; padding:1rem 1.25rem 1.1rem; transition:border-color .35s ease; }
.card .when{ font:500 .82rem 'IBM Plex Mono',monospace; color:var(--muted); }
.card h3{ margin:.25rem 0 .5rem; font:800 1.4rem/1.15 'Bricolage Grotesque',sans-serif; letter-spacing:-.01em; }
.card p{ margin:0 0 .6rem; line-height:1.65; max-width:64ch; }
.card ul{ margin:0; padding-left:1.1rem; line-height:1.65; }
.card.in > *{ animation:slide .42s var(--ease) backwards; }
.card.in > *:nth-child(2){ animation-delay:50ms; } .card.in > *:nth-child(3){ animation-delay:100ms; } .card.in > *:nth-child(4){ animation-delay:150ms; }
@keyframes slide{ from{ opacity:0; transform:translateY(10px); } }

/* Report */
.report{ background:var(--panel); border:1px solid var(--line); border-radius:16px; padding:.3rem 1.3rem 1.1rem; display:flex; flex-direction:column; min-height:440px; }
.tabs{ position:relative; display:flex; gap:.15rem; border-bottom:1px solid var(--line); margin:0 -.5rem; padding:0 .3rem; overflow-x:auto; }
.tab{ background:none; border:0; padding:.9rem .85rem; cursor:pointer; color:var(--muted); font-weight:600; white-space:nowrap; transition:color .2s; }
.tab:hover{ color:var(--text); }
.tab[aria-selected="true"]{ color:var(--text); }
.tab:focus-visible{ outline:3px solid var(--play); outline-offset:-3px; border-radius:8px; }
.ink{ position:absolute; bottom:-1px; left:0; height:3px; width:10px; background:var(--play); border-radius:3px; transition:transform .4s var(--ease), width .4s var(--ease); }
.panel{ padding-top:1.1rem; line-height:1.72; font-size:1.02rem; max-width:66ch; flex:1; }
.panel p{ margin:0 0 .85rem; }
.panel ul{ margin:0 0 .6rem; padding-left:1.15rem; }
.panel li{ margin-bottom:.55rem; animation:slide .45s var(--ease) backwards; animation-delay:calc(var(--k) * 55ms); }
.panel.swap > p{ animation:slide .4s var(--ease) backwards; }
.panel strong{ color:#fff; }
.copy{ align-self:flex-end; margin-top:.4rem; background:none; border:1.5px solid var(--line); border-radius:9px; padding:.4rem .9rem; cursor:pointer; color:var(--muted); font-weight:600; transition:border-color .2s, color .2s; }
.copy:hover{ border-color:var(--play); color:var(--text); }
.copy:focus-visible{ outline:3px solid var(--play); outline-offset:2px; }

@media (prefers-reduced-motion: reduce){ *{ animation:none!important; transition:none!important; } }
</style></head><body>
<div class="app">
  <section aria-label="Video and chapters">
    <div class="monitor">
      <div class="screen" id="screen"></div>
      <div class="readout"><span id="tc">00:00</span><span class="of" id="of"></span><span class="now" id="now"></span></div>
      <a class="yt" id="yt" target="_blank" rel="noopener" hidden>Video not loading? Open it on YouTube at this moment ↗</a>
    </div>
    <div class="timeline">
      <div class="track" id="track" role="tablist" aria-label="Chapters"></div>
      <div class="playhead" id="playhead" aria-hidden="true"></div>
    </div>
    <div class="ticks" id="ticks" aria-hidden="true"></div>
    <article class="card in" id="card" role="tabpanel" aria-live="polite"></article>
  </section>
  <section class="report" aria-label="Report">
    <div class="tabs" id="tabs" role="tablist"><span class="ink" id="ink"></span></div>
    <div class="panel" id="panel" role="tabpanel"></div>
    <button class="copy" id="copy" type="button">Copy</button>
  </section>
</div>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
let sel = 0, tab = 0, tcNow = null;

const fmt = s => { s = Math.round(s); const h = Math.floor(s/3600), m = Math.floor(s%3600/60), x = s%60;
  return (h ? h + ':' + String(m).padStart(2,'0') : String(m).padStart(2,'0')) + ':' + String(x).padStart(2,'0'); };
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const timed = D.chapters.length && D.chapters[0].start !== null;

/* ---- screen ---- */
function setSrc(start, auto){
  if (!D.videoId) return;
  let f = $('screen').querySelector('iframe');
  if (!f){ f = document.createElement('iframe'); f.title = 'YouTube video player'; f.allowFullscreen = true;
    f.allow = 'accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share';
    f.referrerPolicy = 'strict-origin-when-cross-origin'; $('screen').appendChild(f); }
  f.src = 'https://www.youtube-nocookie.com/embed/' + D.videoId + '?rel=0&modestbranding=1&start=' + Math.floor(start||0) + (auto ? '&autoplay=1' : '');
  const a = $('yt'); a.hidden = false; a.href = 'https://www.youtube.com/watch?v=' + D.videoId + '&t=' + Math.floor(start||0) + 's';
}
if (!D.videoId){
  const n = el('div','none'); const w = el('div'); w.append(el('b',null,'Transcript mode'), el('span',null,'Chapters are based on the text you pasted.'));
  n.appendChild(w); $('screen').appendChild(n);
}

/* ---- timeline ---- */
const track = $('track');
D.chapters.forEach((c, i) => {
  const b = el('button','seg'); b.type='button'; b.role='tab'; b.style.flex = c.w + ' 1 0'; b.style.background = c.color; b.style.setProperty('--i', i);
  b.setAttribute('aria-label', 'Chapter ' + (i+1) + ': ' + c.title + (c.startL ? ', starts at ' + c.startL : ''));
  b.append(el('span',null,String(i+1)), el('span','t',c.title));
  b.addEventListener('click', () => select(i, true));
  b.addEventListener('keydown', e => {
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft'){ e.preventDefault();
      const n = Math.max(0, Math.min(D.chapters.length-1, sel + (e.key === 'ArrowRight' ? 1 : -1))); select(n, true); track.children[n].focus(); } });
  track.appendChild(b);
});
const ticks = $('ticks');
if (timed && D.total){ [0,.25,.5,.75,1].forEach(p => ticks.appendChild(el('span',null,fmt(D.total*p)))); }
else { ticks.appendChild(el('span',null,'start')); ticks.appendChild(el('span',null,'end')); }

function layout(){
  [...track.children].forEach(b => b.classList.toggle('wide', b.offsetWidth > 120));
  const b = track.children[sel]; if (b) $('playhead').style.transform = 'translateX(' + b.offsetLeft + 'px)';
  placeInk();
}

/* ---- timecode ---- */
function tween(from, to){
  if (reduce || from == null){ $('tc').textContent = fmt(to); return; }
  const t0 = performance.now();
  const step = t => { const p = Math.min(1,(t-t0)/450), e = 1-Math.pow(1-p,3); $('tc').textContent = fmt(from+(to-from)*e); if (p<1) requestAnimationFrame(step); };
  requestAnimationFrame(step);
}

/* ---- select a chapter ---- */
function select(i, user){
  sel = i; const c = D.chapters[i];
  [...track.children].forEach((b,k) => { b.setAttribute('aria-selected', String(k===i)); b.tabIndex = k===i ? 0 : -1; });
  const head = track.children[i]; $('playhead').style.transform = 'translateX(' + head.offsetLeft + 'px)';
  if (timed){ tween(tcNow, c.start); tcNow = c.start; $('of').textContent = D.total ? '/ ' + fmt(D.total) : ''; }
  else { $('tc').textContent = 'Ch ' + (i+1); $('of').textContent = '/ ' + D.chapters.length; }
  $('now').textContent = c.title;
  const card = $('card'); card.style.setProperty('--c', c.color); card.style.borderLeftColor = c.color; card.replaceChildren();
  card.append(el('div','when','Chapter ' + (i+1) + (c.startL ? '  ·  ' + c.startL + ' – ' + c.endL : '')), el('h3',null,c.title), el('p',null,c.summary));
  if (c.points.length){ const ul = el('ul'); c.points.forEach(p => ul.appendChild(el('li',null,p))); card.appendChild(ul); }
  card.classList.remove('in'); void card.offsetWidth; card.classList.add('in');
  if (user && timed) setSrc(c.start, true);
}

/* ---- report tabs ---- */
const tabs = $('tabs');
D.tabs.forEach((t, i) => { const b = el('button','tab',t.name); b.type='button'; b.role='tab'; b.addEventListener('click', () => openTab(i)); tabs.insertBefore(b, $('ink')); });
function placeInk(){ const b = tabs.querySelectorAll('.tab')[tab]; if (!b) return;
  $('ink').style.width = b.offsetWidth + 'px'; $('ink').style.transform = 'translateX(' + b.offsetLeft + 'px)'; }
function openTab(i){
  tab = i; const p = $('panel');
  tabs.querySelectorAll('.tab').forEach((b,k) => b.setAttribute('aria-selected', String(k===i)));
  p.innerHTML = D.tabs[i].html || '<p>Nothing to show here.</p>';
  p.classList.remove('swap'); void p.offsetWidth; p.classList.add('swap');
  p.querySelectorAll('li').forEach((li,k) => li.style.setProperty('--k', k));
  placeInk();
}
function fallbackCopy(t, done){ const a = document.createElement('textarea'); a.value = t; a.style.position='fixed'; a.style.opacity='0';
  document.body.appendChild(a); a.select(); try { document.execCommand('copy'); done(); } catch(e){} a.remove(); }
$('copy').addEventListener('click', () => { const b = $('copy'), t = D.tabs[tab].text || '';
  const done = () => { b.textContent = 'Copied ✓'; setTimeout(() => b.textContent = 'Copy', 1600); };
  if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(t).then(done).catch(() => fallbackCopy(t, done)); else fallbackCopy(t, done); });

/* ---- go ---- */
if (D.videoId) setSrc(D.chapters[0].start || 0, false);
select(0, false); openTab(0);
requestAnimationFrame(layout);
addEventListener('resize', layout);
if (document.fonts && document.fonts.ready) document.fonts.ready.then(layout);
</script></body></html>
"""


def md_to_html(md: str) -> str:
    """Tiny, safe markdown -> HTML (paragraphs, bullets, **bold**)."""
    out, in_list = [], False
    for line in (md or "").splitlines():
        s = line.strip()
        if not s:
            if in_list:
                out.append("</ul>")
                in_list = False
            continue
        s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html.escape(s))
        bullet = re.match(r"^(?:[-*•]|\d+[.)])\s+(.*)", s)
        if bullet:
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{bullet.group(1)}</li>")
        else:
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<p>{s}</p>")
    if in_list:
        out.append("</ul>")
    return "".join(out)


def viewer_data(chapters, sections, video_id, total_sec):
    weights = []
    for c in chapters:
        timed = c["start"] is not None and c["end"] is not None
        weights.append(max((c["end"] - c["start"]) if timed else len(c["text"]), 1))
    floor = 0.08 * sum(weights)
    weights = [round(max(w, floor), 2) for w in weights]
    return {
        "videoId": video_id,
        "total": total_sec,
        "chapters": [
            {"title": c["title"], "summary": c["summary"], "points": c["points"], "start": c["start"], "end": c["end"],
             "startL": fmt(c["start"]) if c["start"] is not None else "", "endL": fmt(c["end"]) if c["end"] is not None else "",
             "color": COLORS[i % len(COLORS)], "w": weights[i]}
            for i, c in enumerate(chapters)],
        "tabs": [{"name": name.title(), "html": md_to_html(sections.get(name, "")), "text": sections.get(name, "")}
                 for name in ("OVERVIEW", "SUMMARY", "KEY POINTS", "CONCLUSION")],
    }


def render_viewer(chapters, sections, video_id, total_sec):
    payload = json.dumps(viewer_data(chapters, sections, video_id, total_sec)).replace("</", "<\\/")
    page = VIEWER_HTML.replace("__DATA__", payload)
    if hasattr(st, "iframe"):          # newer Streamlit
        st.iframe(page, height=860)
    else:                              # older Streamlit
        components.html(page, height=860, scrolling=True)


# ══════════════════════════════════════════════════════════════
# 4. SESSION STATE
# ══════════════════════════════════════════════════════════════
DEFAULTS = {"chapters": [], "sections": None, "raw_result": "", "transcript": "",
            "video_id": None, "total_sec": None, "messages": []}
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)


def reset_all():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


# ══════════════════════════════════════════════════════════════
# 5. KEY + MODELS
# ══════════════════════════════════════════════════════════════
def key_from_secrets() -> str:
    """Read the key from Streamlit secrets (or an environment variable). There is no key box in the UI."""
    try:
        if "GROQ_API_KEY" in st.secrets:
            return str(st.secrets["GROQ_API_KEY"]).strip()
    except Exception:
        pass
    return os.environ.get("GROQ_API_KEY", "").strip()


def _probe(api_key: str, model: str) -> bool:
    """Send a 1-token request. If it works (or is only rate-limited), the model is usable with this key."""
    try:
        Groq(api_key=api_key).chat.completions.create(
            model=model, messages=[{"role": "user", "content": "hi"}], max_tokens=1)
        return True
    except Exception as error:
        text = str(error).lower()
        return "429" in text or "rate limit" in text


@st.cache_data(ttl=1800, show_spinner=False)
def working_models(api_key: str):
    """Models your key can really use right now. Anything blocked (e.g. paid-only) is left out."""
    try:
        ids = [m.id for m in Groq(api_key=api_key).models.list().data]
    except Exception:
        return []
    ids = [i for i in ids if not any(bad in i.lower() for bad in NOT_CHAT)]
    ids = [m for m in PREFERRED_MODELS if m in ids] + sorted(i for i in ids if i not in PREFERRED_MODELS)
    ids = ids[:12]
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda m: _probe(api_key, m), ids))
    return [m for m, ok in zip(ids, results) if ok]


# ══════════════════════════════════════════════════════════════
# 6. HELPERS
# ══════════════════════════════════════════════════════════════
def fmt(sec):
    if sec is None:
        return "--:--"
    sec = int(sec)
    h, rest = divmod(sec, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def extract_video_id(url: str):
    for pattern in (r"v=([A-Za-z0-9_-]{11})", r"youtu\.be/([A-Za-z0-9_-]{11})",
                    r"youtube\.com/(?:embed|shorts|live)/([A-Za-z0-9_-]{11})"):
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\[[^\]]*\]", " ", text)).strip()


def fetch_snippets(video_id: str):
    """Returns ([(text, start_sec), ...], total_seconds)."""
    preferred = ["en", "en-US", "en-GB", "ur", "hi"]
    try:  # youtube-transcript-api 1.x
        api = YouTubeTranscriptApi()
        try:
            fetched = api.fetch(video_id, languages=preferred)
        except Exception:
            fetched = next(iter(api.list(video_id))).fetch()
        raw = [(s.text, s.start, getattr(s, "duration", 0)) for s in fetched]
    except AttributeError:  # older versions
        raw = [(d["text"], d["start"], d.get("duration", 0)) for d in YouTubeTranscriptApi.get_transcript(video_id)]
    snippets = [(clean(t), s) for t, s, _ in raw if clean(t)]
    total = (raw[-1][1] + raw[-1][2]) if raw else None
    return snippets, total


def parse_wait(message: str):
    if re.search(r"in\s+\d+(?:\.\d+)?ms", message):
        return 1
    m = re.search(r"try again in\s*(?:(\d+)m)?\s*(?:(\d+(?:\.\d+)?)s)?", message)
    if m and (m.group(1) or m.group(2)):
        return int(m.group(1) or 0) * 60 + float(m.group(2) or 0)
    return 20


def ask_groq(client, models, messages, max_tokens=1200, temperature=0.3):
    """Call Groq. Waits briefly on rate limits and moves to another model if one isn't usable."""
    last = None
    for model in models[:4]:
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=model, messages=messages, max_tokens=max_tokens, temperature=temperature)
                text = resp.choices[0].message.content or ""
                return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
            except Exception as error:
                last, text = error, str(error).lower()
                if "429" in text or "rate limit" in text:
                    wait = parse_wait(text)
                    if wait > 40 or attempt == 2:
                        break
                    st.toast(f"Free-tier limit reached. Waiting {int(wait) + 1}s, then retrying…", icon="⏳")
                    time.sleep(wait + 1)
                    continue
                if any(k in text for k in ("404", "403", "model_not_found", "decommission",
                                           "does not exist", "permission", "not have access")):
                    break
                raise
    raise last


# ══════════════════════════════════════════════════════════════
# 7. CHAPTERS + REPORT
# ══════════════════════════════════════════════════════════════
def build_groups(snippets, total_sec):
    total_chars = sum(len(t) + 1 for t, _ in snippets)
    size = min(9000, max(2500, total_chars // 8))
    groups, cur, cur_len, cur_start = [], [], 0, None
    for text, start in snippets:
        if cur and cur_len + len(text) > size:
            groups.append((cur_start, " ".join(cur)))
            cur, cur_len, cur_start = [], 0, None
        if cur_start is None:
            cur_start = start
        cur.append(text)
        cur_len += len(text) + 1
    if cur:
        groups.append((cur_start, " ".join(cur)))
    chapters = []
    for i, (start, text) in enumerate(groups):
        end = None if start is None else (groups[i + 1][0] if i + 1 < len(groups) else (total_sec or start))
        chapters.append({"start": start, "end": end, "text": text, "title": f"Part {i + 1}", "summary": "", "points": []})
    return chapters


def parse_chapter(raw: str, fallback_title: str):
    title = re.search(r"TITLE:\s*(.+)", raw)
    summary = re.search(r"SUMMARY:\s*(.+?)(?:\n\s*POINTS:|\Z)", raw, flags=re.S)
    points = re.findall(r"^\s*[-•*]\s*(.+)$", raw, flags=re.M)
    return {
        "title": title.group(1).strip().strip("*#\"'") if title else fallback_title,
        "summary": re.sub(r"\s+", " ", summary.group(1)).strip() if summary else raw.strip()[:300],
        "points": [p.strip() for p in points][:4],
    }


def parse_sections(text: str):
    parts = re.split(r"^##\s*(OVERVIEW|SUMMARY|KEY POINTS|CONCLUSION)\s*$", text, flags=re.M | re.I)
    out = {"OVERVIEW": "", "SUMMARY": "", "KEY POINTS": "", "CONCLUSION": ""}
    for i in range(1, len(parts) - 1, 2):
        out[parts[i].upper()] = parts[i + 1].strip()
    return out


def show_reel(placeholder, active: int, note: str):
    names = ["Reading captions", "Finding chapters", "Writing notes"]
    items = "".join(f'<li class="{"done" if i < active else "active" if i == active else ""}">{n}</li>'
                    for i, n in enumerate(names))
    placeholder.markdown(
        f'<div class="reel" role="status" aria-live="polite"><div class="film"></div><ol>{items}</ol>'
        f'<p class="note">{note}</p></div>', unsafe_allow_html=True)


def make_chapters(client, models, snippets, total_sec, placeholder):
    chapters = build_groups(snippets, total_sec)
    for i, ch in enumerate(chapters):
        show_reel(placeholder, 1, f"Chapter {i + 1} of {len(chapters)}…")
        raw = ask_groq(client, models, [
            {"role": "system", "content": "You summarize one section of a video transcript faithfully and concisely."},
            {"role": "user", "content": (
                "Reply in EXACTLY this format and nothing else:\n"
                "TITLE: <a 3-6 word chapter title>\n"
                "SUMMARY: <1-2 sentences>\n"
                "POINTS:\n- <short point>\n- <short point>\n- <short point>\n\n"
                f"TRANSCRIPT SECTION:\n{ch['text']}")},
        ], max_tokens=400)
        ch.update(parse_chapter(raw, f"Part {i + 1}"))
    return chapters


def write_report(client, models, chapters, detail):
    material = "\n\n".join(
        f"Chapter {i + 1} ({fmt(c['start'])}) {c['title']}: {c['summary']}\n" + "\n".join(f"- {p}" for p in c["points"])
        for i, c in enumerate(chapters))[:MATERIAL_CAP]
    prompt = f"""You are an expert editor. Using ONLY the chapter notes below, write a clean report.
{DETAIL[detail]}

Use EXACTLY these four headings, in this order, each on its own line:
## OVERVIEW
(2-3 sentences: what the video is about, who it is for, the main takeaway)
## SUMMARY
(clear prose in short paragraphs)
## KEY POINTS
(markdown bullets; start each with a **bold phrase**)
## CONCLUSION
(the final message or a recommended next step)

Do not invent facts. Plain, friendly English.

CHAPTER NOTES:
{material}"""
    return ask_groq(client, models, [{"role": "user", "content": prompt}], max_tokens=1600)


def pick_chapters(question, chapters, k=2):
    words = set(re.findall(r"[a-zA-Z]{4,}", question.lower()))
    score = lambda i: -sum(w in (chapters[i]["text"] + " " + chapters[i]["title"]).lower() for w in words)
    return sorted(sorted(range(len(chapters)), key=score)[:k])


def answer_question(client, models, question):
    chapters = st.session_state.chapters
    sections = st.session_state.sections or {}
    context = "\n\n".join(
        f"[Chapter {i + 1} · {fmt(chapters[i]['start'])}] {chapters[i]['title']}\n{chapters[i]['text'][:3500]}"
        for i in pick_chapters(question, chapters))
    system = (
        "You answer follow-up questions about a YouTube video using the summary and excerpts below. "
        "If the answer isn't there, say so honestly. Be clear and concise. "
        "When a chapter has a timestamp, mention it like (04:32) so the person can jump there.\n\n"
        f"OVERVIEW:\n{sections.get('OVERVIEW', '')}\n\nEXCERPTS:\n{context}")
    history = st.session_state.messages[-6:]
    return ask_groq(client, models, [{"role": "system", "content": system}] + history +
                    [{"role": "user", "content": question}], max_tokens=700)


def friendly_error(error: Exception) -> str:
    if isinstance(error, UserError):
        return str(error)
    text = str(error).lower()
    if "disabled" in text:
        return "This video has captions turned off. Open **Paste transcript** and paste the text instead."
    if "no transcript" in text or "notranscriptfound" in text:
        return "No captions were found for this video. Try another video or use **Paste transcript**."
    if "ip" in text and ("block" in text or "ban" in text):
        return "YouTube is blocking caption requests from this network. Use **Paste transcript**, or try again later."
    if "401" in text or "invalid api key" in text:
        return "Groq rejected the API key. Check the value of GROQ_API_KEY in your secrets."
    if "429" in text or "rate" in text:
        return "The free Groq limit is used up for now. Wait a minute, or pick another model in the sidebar."
    return f"Something went wrong: {error}"


# ══════════════════════════════════════════════════════════════
# 8. SIDEBAR
# ══════════════════════════════════════════════════════════════
api_key = key_from_secrets()
with st.sidebar:
    st.markdown("### Configuration")
    if api_key:
        st.success("API key loaded from secrets", icon="🔒")
    else:
        st.error("No API key found", icon="🔑")

    available = []
    if api_key:
        with st.spinner("Checking which models your key can use…"):
            available = working_models(api_key)
        if available:
            model = st.selectbox("Model", available, help="Only models that answered a test request with your key are listed.")
        else:
            model = PREFERRED_MODELS[0]
            st.warning("Couldn't confirm any model for this key. Check the key and your internet connection.", icon="⚠️")
        if st.button("Re-check models", use_container_width=True):
            working_models.clear()
            st.rerun()
    else:
        model = PREFERRED_MODELS[0]

    detail = st.select_slider("Summary detail", options=list(DETAIL.keys()), value="Standard")
    st.divider()
    st.button("Start over", on_click=reset_all, use_container_width=True)

models_chain = [model] + [m for m in available if m != model]


# ══════════════════════════════════════════════════════════════
# 9. HEADER + INPUT
# ══════════════════════════════════════════════════════════════
has_result = bool(st.session_state.chapters)
WIDTHS = (3, 5, 2, 4, 3, 2)

if has_result:
    mini = "".join(f'<i style="--c:{COLORS[i % 5]};--w:{w}"></i>' for i, w in enumerate(WIDTHS[:5]))
    st.markdown(f'<div class="brand"><h1>ClipNotes</h1><div class="mini" aria-hidden="true">{mini}</div></div>',
                unsafe_allow_html=True)
else:
    bars = "".join(f'<i style="--c:{COLORS[i % 5]};--w:{w};--d:{i}"></i>' for i, w in enumerate(WIDTHS))
    st.markdown(
        f'<div class="hero"><div class="hero-bar" aria-hidden="true">{bars}<span class="sweep"></span></div>'
        '<h1>Cut any video into chapters.</h1>'
        '<p>Paste a YouTube link. ClipNotes finds the chapters, writes the summary and key points, '
        'and lets you ask the video anything.</p></div>', unsafe_allow_html=True)

if not api_key:
    st.markdown(
        '<div class="setup"><h3>One-time setup: add your Groq key</h3><ol>'
        '<li>Create a free key at <a href="https://console.groq.com/keys" target="_blank" style="color:#FF5A36">console.groq.com/keys</a>.</li>'
        '<li>Save it as a <b>secret</b> (it is never shown in the app):</li></ol></div>', unsafe_allow_html=True)
    st.code('# .streamlit/secrets.toml  (or Streamlit Cloud → Manage app → Settings → Secrets)\nGROQ_API_KEY = "gsk_your_key_here"',
            language="toml")
    st.caption("Then reload this page.")


def input_forms():
    tab_link, tab_paste = st.tabs(["YouTube link", "Paste transcript"])
    with tab_link:
        with st.form("link_form", border=False):
            c1, c2 = st.columns([5, 1.6])
            url = c1.text_input("YouTube link", placeholder="https://www.youtube.com/watch?v=…", label_visibility="collapsed")
            go_link = c2.form_submit_button("Cut chapters", type="primary", use_container_width=True, disabled=not api_key)
    with tab_paste:
        with st.form("paste_form", border=False):
            pasted = st.text_area("Transcript", height=140, label_visibility="collapsed",
                                  placeholder="Paste the transcript here (YouTube: ⋯ → Show transcript → copy).")
            go_paste = st.form_submit_button("Summarize transcript", type="primary", disabled=not api_key)
    return url, go_link, pasted, go_paste


if has_result:
    with st.expander("Analyze another video"):
        url, go_link, pasted, go_paste = input_forms()
else:
    with st.container(key="slate"):
        url, go_link, pasted, go_paste = input_forms()


# ══════════════════════════════════════════════════════════════
# 10. RUN
# ══════════════════════════════════════════════════════════════
if go_link or go_paste:
    reel = st.empty()
    try:
        video_id, total_sec = None, None
        show_reel(reel, 0, "Getting the transcript…")
        if go_link:
            video_id = extract_video_id(url or "")
            if not video_id:
                raise UserError("That doesn't look like a YouTube link. Try one like https://www.youtube.com/watch?v=…")
            snippets, total_sec = fetch_snippets(video_id)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", clean(pasted or ""))
            snippets = [(s, None) for s in sentences if s]
        transcript = " ".join(t for t, _ in snippets)
        if len(transcript) < 200:
            raise UserError("That's too short to summarize. Please provide at least a few paragraphs.")

        client = Groq(api_key=api_key)
        chapters = make_chapters(client, models_chain, snippets, total_sec, reel)
        show_reel(reel, 2, "Putting the report together…")
        raw = write_report(client, models_chain, chapters, detail)

        st.session_state.update(
            chapters=chapters, sections=parse_sections(raw), raw_result=raw, transcript=transcript,
            video_id=video_id, total_sec=total_sec, messages=[])
        reel.empty()
        st.rerun()
    except Exception as error:
        reel.empty()
        st.error(friendly_error(error), icon="⚠️")


# ══════════════════════════════════════════════════════════════
# 11. RESULTS  (or empty state)
# ══════════════════════════════════════════════════════════════
chapters = st.session_state.chapters

if not chapters:
    st.markdown(
        '<div class="how">'
        '<div style="--c:#FF6B6B"><b>Chapters you can jump to</b>Every topic gets a colour and a timestamp on a timeline.</div>'
        '<div style="--c:#2EC4B6"><b>A clean report</b>Overview, summary, key points and a conclusion.</div>'
        '<div style="--c:#9B7BFF"><b>Ask the video</b>Follow-up questions are answered from the transcript, with timestamps.</div>'
        '</div>', unsafe_allow_html=True)
else:
    sections = st.session_state.sections
    words = len(st.session_state.transcript.split())
    length = fmt(st.session_state.total_sec) if st.session_state.total_sec else "n/a"
    st.markdown(
        f'<div class="chips"><span class="chip"><b>{len(chapters)}</b> chapters</span>'
        f'<span class="chip"><b>{words:,}</b> words</span>'
        f'<span class="chip"><b>{max(1, round(words / 220))} min</b> to read</span>'
        f'<span class="chip">video length <b>{length}</b></span></div>', unsafe_allow_html=True)

    render_viewer(chapters, sections, st.session_state.video_id, st.session_state.total_sec)

    export = "# Video notes\n\n" + "\n\n".join(f"## {k.title()}\n{v}" for k, v in sections.items() if v)
    export += "\n\n## Chapters\n" + "\n".join(f"- {fmt(c['start'])} **{c['title']}** — {c['summary']}" for c in chapters)
    st.download_button("Download notes (.md)", export, file_name="video_notes.md", mime="text/markdown")

    # ---- Chat ----
    st.markdown('<div class="ask-title"><h3>Ask the video</h3><span></span></div>', unsafe_allow_html=True)
    suggestion = None
    if not st.session_state.messages:
        q1, q2, q3 = st.columns(3)
        if q1.button("What are the main arguments?", use_container_width=True):
            suggestion = "What are the main arguments made in this video?"
        if q2.button("Explain it like I'm 12", use_container_width=True):
            suggestion = "Explain the core idea of this video like I'm 12 years old."
        if q3.button("What should I do next?", use_container_width=True):
            suggestion = "Based on this video, what actionable steps should I take?"

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask anything about this video…") or suggestion
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching the video…"):
                try:
                    reply = answer_question(Groq(api_key=api_key), models_chain, question)
                except Exception as error:
                    reply = "⚠️ " + friendly_error(error)
            st.markdown(reply)
        st.session_state.messages.append({"role": "assistant", "content": reply})

    with st.expander("Full transcript"):
        st.text_area("Transcript", st.session_state.transcript, height=300, label_visibility="collapsed")
