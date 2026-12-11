"""
ClipNotes — YouTube summarizer with an "Edit Suite" look.
Streamlit + Groq (free tier) + youtube-transcript-api

Setup:
    pip install -r requirements.txt
    # put your key in .streamlit/secrets.toml  ->  GROQ_API_KEY = "gsk_..."
    streamlit run app.py
"""

import math
import os
import re
import time

import streamlit as st
from groq import Groq
from youtube_transcript_api import YouTubeTranscriptApi

# ══════════════════════════════════════════════════════════════
# 1. SETTINGS
# ══════════════════════════════════════════════════════════════
st.set_page_config(page_title="ClipNotes", page_icon="🎞️", layout="wide", initial_sidebar_state="expanded")

PREFERRED_MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]   # used if the live list can't be fetched
NOT_CHAT = ("whisper", "guard", "tts", "orpheus", "playai", "embed", "safeguard", "distil")

DETAIL = {
    "Brief": "Summary: 3-4 sentences. Key points: 4-5 bullets.",
    "Standard": "Summary: 5-7 sentences. Key points: 6-8 bullets.",
    "Detailed": "Summary: 8-12 sentences. Key points: 9-12 bullets with supporting detail.",
}
CHAPTER_COLORS = ["#FF6B6B", "#FFB547", "#2EC4B6", "#4DA3FF", "#9B7BFF"]   # coral, amber, teal, sky, violet
PLAYHEAD = "#FF5A36"
MATERIAL_CAP = 14000


class UserError(Exception):
    """An error whose message is already friendly enough to show as-is."""


# ══════════════════════════════════════════════════════════════
# 2. THEME (dark by default, light on request)
# ══════════════════════════════════════════════════════════════
THEMES = {
    "dark":  {"BG": "#1C2028", "PANEL": "#262C38", "LINE": "#3A4254", "TEXT": "#EEF1F6", "MUTED": "#AAB3C5", "INPUT": "#171B22"},
    "light": {"BG": "#F3F5F9", "PANEL": "#FFFFFF", "LINE": "#D3D9E4", "TEXT": "#1A1F2B", "MUTED": "#4A5468", "INPUT": "#FFFFFF"},
}

BASE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@500&display=swap');

html, body, [class*="css"], .stApp { font-family:'IBM Plex Sans',sans-serif; }
.stApp { background:__BG__; color:__TEXT__; }
.stApp p, .stApp li, .stApp label, .stApp span { color:__TEXT__; }
header[data-testid="stHeader"] { background:transparent; }
[data-testid="stToolbar"] [data-testid="stAppDeployButton"], #MainMenu, footer { display:none; }
.block-container { padding-top:1.4rem; max-width:1180px; }

h1,h2,h3,h4 { font-family:'Bricolage Grotesque',sans-serif!important; color:__TEXT__!important; letter-spacing:-0.01em; }

/* Sidebar */
section[data-testid="stSidebar"] { background:__PANEL__; border-right:1px solid __LINE__; }

/* Brand */
.brand { display:flex; align-items:flex-end; gap:1rem; flex-wrap:wrap; margin-bottom:.2rem; }
.brand h1 { font-size:clamp(2rem,4.5vw,3rem); font-weight:800; margin:0; line-height:1; }
.brand .bars { display:flex; gap:3px; height:.9rem; width:7.5rem; margin-bottom:.45rem; }
.brand .bars i { display:block; height:100%; border-radius:3px; }
.tagline { color:__MUTED__!important; font-size:1.05rem; margin:.5rem 0 1.1rem 0; max-width:62ch; }

/* Slate (input panel) */
.st-key-slate { background:__PANEL__; border:1px solid __LINE__; border-radius:14px; padding:1rem 1.1rem; margin-bottom:1.2rem; }

/* Inputs */
.stTextInput input, .stTextArea textarea, div[data-baseweb="select"] > div {
  background:__INPUT__!important; color:__TEXT__!important; border:1.5px solid __LINE__!important; border-radius:10px!important;
}
.stTextInput input:focus, .stTextArea textarea:focus { border-color:__PLAY__!important; box-shadow:0 0 0 3px #FF5A3633!important; }

/* Buttons */
.stButton>button, .stDownloadButton>button {
  min-height:2.8rem; border-radius:10px; font-weight:600; background:__PANEL__; color:__TEXT__; border:1.5px solid __LINE__;
}
.stButton>button:hover, .stDownloadButton>button:hover { border-color:__PLAY__; color:__TEXT__; }
.stButton>button[kind="primary"] { background:__PLAY__; color:#14161C; border-color:__PLAY__; }
.stButton>button[kind="primary"]:hover { background:#FF7A5C; color:#14161C; }
button:focus-visible { outline:3px solid __PLAY__!important; outline-offset:2px; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap:.3rem; border-bottom:1px solid __LINE__; }
.stTabs [data-baseweb="tab"] { color:__MUTED__; font-weight:600; padding:.65rem .9rem; }
.stTabs [aria-selected="true"] { color:__TEXT__!important; }
.stTabs [data-baseweb="tab-highlight"] { background:__PLAY__!important; }

/* Timeline of chapter buttons */
.st-key-timeline [data-testid="stHorizontalBlock"] { gap:3px!important; flex-wrap:nowrap!important; }
.st-key-timeline [data-testid="stColumn"] { min-width:0!important; width:auto!important; }
.st-key-timeline .stButton>button { width:100%; min-height:2.9rem; padding:0; font-family:'IBM Plex Mono',monospace; font-weight:500; transition:opacity .15s, transform .15s; }
.timeline-cap { display:flex; justify-content:space-between; font-family:'IBM Plex Mono',monospace; font-size:.8rem; color:__MUTED__; margin:.35rem 0 .2rem 0; }

/* Chips + chapter card */
.chips { display:flex; flex-wrap:wrap; gap:.5rem; margin:.2rem 0 1rem 0; }
.chip { border:1px solid __LINE__; background:__PANEL__; border-radius:999px; padding:.3rem .8rem; font-size:.9rem; color:__MUTED__; }
.chip b { color:__TEXT__; font-weight:600; }
.chapter-card { background:__PANEL__; border:1px solid __LINE__; border-left-width:6px; border-radius:12px; padding:1rem 1.2rem; margin-top:.8rem; }
.chapter-card .time { font-family:'IBM Plex Mono',monospace; font-size:.85rem; color:__MUTED__; }
.chapter-card h3 { margin:.2rem 0 .5rem 0; font-size:1.35rem; }
.chapter-card p, .chapter-card li { line-height:1.65; max-width:70ch; }

/* Report panels */
.st-key-report { background:__PANEL__; border:1px solid __LINE__; border-radius:14px; padding:.4rem 1.1rem 1rem 1.1rem; }
.st-key-report p, .st-key-report li { line-height:1.7; max-width:70ch; font-size:1.02rem; }

/* Chat */
div[data-testid="stChatMessage"] { background:__PANEL__; border:1px solid __LINE__; border-radius:12px; }

/* Empty state */
.empty { border:1.5px dashed __LINE__; border-radius:14px; padding:1.6rem 1.4rem; color:__MUTED__; }
.empty .ghost { display:flex; gap:3px; height:2.2rem; margin-bottom:1rem; }
.empty .ghost i { display:block; height:100%; border-radius:4px; background:__LINE__; }
.empty h3 { margin:0 0 .3rem 0; }

/* Film-reel loader */
.reel { background:__PANEL__; border:1px solid __LINE__; border-radius:14px; padding:1.1rem 1.2rem; }
.film { position:relative; height:46px; border-radius:6px; background:#0E1015; overflow:hidden;
  background-image:linear-gradient(90deg,#FF6B6B 0 20%,#FFB547 20% 40%,#2EC4B6 40% 60%,#4DA3FF 60% 80%,#9B7BFF 80% 100%);
  background-size:100% 26px; background-repeat:no-repeat; background-position:0 10px; }
.film::before, .film::after { content:""; position:absolute; left:0; right:0; height:6px;
  background:repeating-linear-gradient(90deg,#EEF1F6 0 10px,transparent 10px 20px); animation:roll 1s linear infinite; }
.film::before { top:2px; } .film::after { bottom:2px; }
@keyframes roll { from{background-position:0 0;} to{background-position:-20px 0;} }
.reel ol { list-style:none; display:flex; gap:1.2rem; flex-wrap:wrap; padding:0; margin:.9rem 0 .3rem 0; }
.reel li { color:__MUTED__; font-weight:500; }
.reel li.active { color:__TEXT__; font-weight:600; }
.reel li.active::before { content:"● "; color:__PLAY__; }
.reel li.done::before { content:"✓ "; color:#2EC4B6; }
.reel .note { color:__MUTED__; margin:0; font-size:.95rem; }

@media (prefers-reduced-motion: reduce) { * { animation:none!important; transition:none!important; } }
</style>
"""


def inject_css(light: bool, n_chapters: int, selected: int):
    theme = THEMES["light" if light else "dark"]
    css = BASE_CSS.replace("__PLAY__", PLAYHEAD)
    for token, value in theme.items():
        css = css.replace(f"__{token}__", value)
    extra = ""
    for i in range(n_chapters):
        color = CHAPTER_COLORS[i % len(CHAPTER_COLORS)]
        extra += (f".st-key-seg_{i} button{{background:{color}!important;color:#12141A!important;"
                  f"border:2px solid transparent!important;opacity:.72;}}"
                  f".st-key-seg_{i} button:hover{{opacity:1;}}")
    if n_chapters:
        extra += (f".st-key-seg_{selected} button{{opacity:1!important;border-color:{theme['TEXT']}!important;"
                  f"transform:translateY(-3px);box-shadow:0 5px 0 {PLAYHEAD};}}")
    st.markdown(css + f"<style>{extra}</style>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# 3. SESSION STATE
# ══════════════════════════════════════════════════════════════
DEFAULTS = {
    "chapters": [], "sections": None, "raw_result": "", "transcript": "",
    "video_id": None, "total_sec": None, "selected": 0, "messages": [], "model_chain": [],
}
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)


def reset_all():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


def select_chapter(i: int):
    st.session_state.selected = i


# ══════════════════════════════════════════════════════════════
# 4. KEY + MODELS
# ══════════════════════════════════════════════════════════════
def key_from_secrets() -> str:
    """Read the key from Streamlit secrets (or an environment variable). Never shown in the UI."""
    try:
        if "GROQ_API_KEY" in st.secrets:
            return str(st.secrets["GROQ_API_KEY"])
    except Exception:
        pass
    return os.environ.get("GROQ_API_KEY", "")


@st.cache_data(ttl=3600, show_spinner=False)
def list_chat_models(api_key: str):
    """Ask Groq which models this key can see; fall back to a safe default list."""
    try:
        ids = [m.id for m in Groq(api_key=api_key).models.list().data]
        ids = [i for i in ids if not any(bad in i.lower() for bad in NOT_CHAT)]
        ordered = [m for m in PREFERRED_MODELS if m in ids] + sorted(i for i in ids if i not in PREFERRED_MODELS)
        return ordered or PREFERRED_MODELS
    except Exception:
        return PREFERRED_MODELS


# ══════════════════════════════════════════════════════════════
# 5. HELPERS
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
    snippets = [(clean(t), st_) for t, st_, _ in raw if clean(t)]
    total = (raw[-1][1] + raw[-1][2]) if raw else None
    return snippets, total


def parse_wait(message: str):
    """How long does Groq want us to wait? (seconds)"""
    if re.search(r"in\s+\d+(?:\.\d+)?ms", message):
        return 1
    m = re.search(r"try again in\s*(?:(\d+)m)?\s*(?:(\d+(?:\.\d+)?)s)?", message)
    if m and (m.group(1) or m.group(2)):
        return int(m.group(1) or 0) * 60 + float(m.group(2) or 0)
    return 20


def ask_groq(client, models, messages, max_tokens=1200, temperature=0.3):
    """Call Groq. Waits briefly on rate limits and falls back to another model if one isn't available."""
    last = None
    for model in models[:4]:
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=model, messages=messages, max_tokens=max_tokens, temperature=temperature)
                return resp.choices[0].message.content
            except Exception as error:
                last, text = error, str(error).lower()
                if "429" in text or "rate limit" in text:
                    wait = parse_wait(text)
                    if wait > 40 or attempt == 2:
                        break                     # try the next model instead of waiting minutes
                    st.toast(f"Free-tier limit reached. Waiting {int(wait) + 1}s, then retrying…", icon="⏳")
                    time.sleep(wait + 1)
                    continue
                if any(k in text for k in ("404", "403", "model_not_found", "decommission",
                                           "does not exist", "permission", "not have access")):
                    break                         # model not usable with this key -> next model
                raise
    raise last


# ══════════════════════════════════════════════════════════════
# 6. CHAPTERS + REPORT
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
        if start is None:
            end = None
        else:
            end = groups[i + 1][0] if i + 1 < len(groups) else (total_sec or start)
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
    items = "".join(
        f'<li class="{"done" if i < active else "active" if i == active else ""}">{n}</li>' for i, n in enumerate(names))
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
        ], max_tokens=350)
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
        return "The free Groq limit is used up for now. Wait a minute, or pick a different model in the sidebar."
    return f"Something went wrong: {error}"


# ══════════════════════════════════════════════════════════════
# 7. SIDEBAR
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### Configuration")
    secret_key = key_from_secrets()
    if secret_key:
        api_key = secret_key
        st.success("API key loaded from secrets", icon="🔒")
    else:
        api_key = st.text_input("Groq API key", type="password", placeholder="gsk_…",
                                help="Better: add GROQ_API_KEY to .streamlit/secrets.toml so it never appears here.")
        st.info("No key found in secrets. Paste one for this session, or add it to `.streamlit/secrets.toml`.", icon="🔑")

    available = list_chat_models(api_key) if api_key else PREFERRED_MODELS
    model = st.selectbox("Model", available, help="Fetched live from Groq for your key.")
    detail = st.select_slider("Summary detail", options=list(DETAIL.keys()), value="Standard")
    light = st.toggle("Light mode", value=False)
    st.divider()
    st.button("Start over", on_click=reset_all, use_container_width=True)
    st.caption("Tip: smaller models usually have bigger free allowances for long videos.")

models_chain = [model] + [m for m in available if m != model]
inject_css(light, len(st.session_state.chapters), st.session_state.selected)


# ══════════════════════════════════════════════════════════════
# 8. HEADER + INPUT
# ══════════════════════════════════════════════════════════════
bars = "".join(f'<i style="background:{c};flex:{w}"></i>' for c, w in zip(CHAPTER_COLORS, (3, 5, 2, 4, 3)))
st.markdown(
    f'<div class="brand"><h1>ClipNotes</h1><div class="bars" aria-hidden="true">{bars}</div></div>'
    '<p class="tagline">Turn a YouTube video into chapters, notes and answers. Click a chapter to jump to that moment.</p>',
    unsafe_allow_html=True)

with st.container(key="slate"):
    tab_link, tab_paste = st.tabs(["YouTube link", "Paste transcript"])
    with tab_link:
        url = st.text_input("YouTube link", placeholder="https://www.youtube.com/watch?v=…", label_visibility="collapsed")
        go_link = st.button("Summarize video", type="primary", key="go_link")
    with tab_paste:
        pasted = st.text_area("Transcript", height=150, label_visibility="collapsed",
                              placeholder="Paste the transcript here (YouTube: ⋯ → Show transcript → copy).")
        go_paste = st.button("Summarize transcript", type="primary", key="go_paste")

# ══════════════════════════════════════════════════════════════
# 9. RUN
# ══════════════════════════════════════════════════════════════
if go_link or go_paste:
    reel = st.empty()
    try:
        if not api_key:
            raise UserError("Add your Groq API key to `.streamlit/secrets.toml` (or paste it in the sidebar) first.")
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
            video_id=video_id, total_sec=total_sec, selected=0, messages=[])
        reel.empty()
        st.rerun()
    except Exception as error:
        reel.empty()
        st.error(friendly_error(error), icon="⚠️")

# ══════════════════════════════════════════════════════════════
# 10. RESULTS  (or empty state)
# ══════════════════════════════════════════════════════════════
chapters = st.session_state.chapters

if not chapters:
    ghost = "".join(f'<i style="flex:{w}"></i>' for w in (3, 5, 2, 4, 3, 2))
    st.markdown(
        f'<div class="empty"><div class="ghost" aria-hidden="true">{ghost}</div>'
        '<h3>Your timeline will appear here</h3>'
        '<p>Paste a link above and press <b>Summarize video</b>. You\'ll get a colour-coded chapter timeline, '
        'a clean report, and a chat to ask the video anything. No captions? Use <b>Paste transcript</b>.</p></div>',
        unsafe_allow_html=True)
else:
    sections = st.session_state.sections
    sel = min(st.session_state.selected, len(chapters) - 1)
    ch = chapters[sel]
    words = len(st.session_state.transcript.split())
    length = fmt(st.session_state.total_sec) if st.session_state.total_sec else "n/a"
    st.markdown(
        f'<div class="chips"><span class="chip"><b>{len(chapters)}</b> chapters</span>'
        f'<span class="chip"><b>{words:,}</b> words</span>'
        f'<span class="chip"><b>{max(1, round(words / 220))} min</b> to read</span>'
        f'<span class="chip">video length <b>{length}</b></span></div>', unsafe_allow_html=True)

    left, right = st.columns([1.05, 1], gap="large")

    # ---- LEFT: player + timeline + chapter ----
    with left:
        if st.session_state.video_id:
            start = int(ch["start"] or 0)
            st.video(f"https://www.youtube.com/watch?v={st.session_state.video_id}", start_time=start)

        weights = []
        for c in chapters:
            span = (c["end"] - c["start"]) if (c["start"] is not None and c["end"] is not None) else len(c["text"])
            weights.append(max(span, 1))
        floor = 0.07 * sum(weights)
        weights = [max(w, floor) for w in weights]

        st.markdown(
            f'<div class="timeline-cap"><span>00:00</span><span>click a chapter</span><span>{length}</span></div>',
            unsafe_allow_html=True)
        with st.container(key="timeline"):
            for col, i in zip(st.columns(weights), range(len(chapters))):
                col.button(str(i + 1), key=f"seg_{i}", on_click=select_chapter, args=(i,),
                           help=f"{chapters[i]['title']} ({fmt(chapters[i]['start'])})", use_container_width=True)

        color = CHAPTER_COLORS[sel % len(CHAPTER_COLORS)]
        points = "".join(f"<li>{p}</li>" for p in ch["points"])
        st.markdown(
            f'<div class="chapter-card" style="border-left-color:{color}">'
            f'<div class="time">Chapter {sel + 1} · {fmt(ch["start"])} – {fmt(ch["end"])}</div>'
            f'<h3>{ch["title"]}</h3><p>{ch["summary"]}</p><ul>{points}</ul></div>', unsafe_allow_html=True)

    # ---- RIGHT: report ----
    with right:
        with st.container(key="report"):
            t1, t2, t3, t4 = st.tabs(["Overview", "Summary", "Key points", "Conclusion"])
            if any(sections.values()):
                t1.markdown(sections["OVERVIEW"])
                t2.markdown(sections["SUMMARY"])
                t3.markdown(sections["KEY POINTS"])
                t4.markdown(sections["CONCLUSION"])
            else:
                t1.markdown(st.session_state.raw_result)

        export = "# Video notes\n\n" + "\n\n".join(f"## {k.title()}\n{v}" for k, v in sections.items() if v)
        export += "\n\n## Chapters\n" + "\n".join(f"- {fmt(c['start'])} **{c['title']}** — {c['summary']}" for c in chapters)
        st.download_button("Download notes (.md)", export, file_name="video_notes.md", mime="text/markdown")
        with st.expander("Copy all notes"):
            st.code(export, language="markdown", wrap_lines=True)

    # ---- Chat ----
    st.markdown("### Ask the director")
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
