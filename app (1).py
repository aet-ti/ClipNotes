"""
🎬 ClipNotes — YouTube Video Summarizer
Built with Streamlit + Groq (free tier) + youtube-transcript-api

Run it:
    pip install -r requirements.txt
    streamlit run app.py
"""

import os
import re
import time

import streamlit as st
from groq import Groq
from youtube_transcript_api import YouTubeTranscriptApi

# ──────────────────────────────────────────────────────────────
# 1. PAGE SETUP
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ClipNotes · YouTube Summarizer",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODELS = {
    "Llama 3.3 70B — best quality": "llama-3.3-70b-versatile",
    "Llama 3.1 8B — fastest": "llama-3.1-8b-instant",
}

DETAIL_LEVELS = {
    "Brief": "Keep everything tight: summary of 3-4 sentences, 4-5 key points.",
    "Standard": "Summary of 5-7 sentences, 6-8 key points.",
    "Detailed": "Summary of 8-12 sentences, 9-12 key points with supporting detail.",
}

CHUNK_CHARS = 9000        # size of each piece sent to the model (keeps us inside free limits)
MATERIAL_CAP = 14000      # max characters used for the final summary prompt


# ──────────────────────────────────────────────────────────────
# 2. STYLING  (all the "creative" look lives here)
# ──────────────────────────────────────────────────────────────
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,800&family=DM+Sans:wght@400;500;700&display=swap');

:root{
  --ink:#12102B;        /* page background  */
  --ink-2:#1B1840;      /* cards            */
  --ink-3:#26225A;      /* borders / hover  */
  --paper:#F4F1FF;      /* main text         */
  --muted:#B4AEDB;      /* secondary text    */
  --highlighter:#FFD84D;/* the one bold accent */
  --coral:#FF7A7A;      /* errors            */
  --mint:#5EEAD4;       /* success           */
}

html, body, [class*="css"], .stApp { font-family:'DM Sans',sans-serif; }
.stApp{
  background:
    radial-gradient(900px 500px at 85% -10%, #3A2F8F55 0%, transparent 60%),
    radial-gradient(700px 400px at -10% 30%, #FFD84D12 0%, transparent 60%),
    var(--ink);
  color:var(--paper);
}
#MainMenu, footer, header[data-testid="stHeader"]{ visibility:hidden; height:0; }
.block-container{ padding-top:1.6rem; max-width:1100px; }

/* Sidebar */
section[data-testid="stSidebar"]{ background:#0D0B22; border-right:1px solid var(--ink-3); }
section[data-testid="stSidebar"] *{ color:var(--paper); }

/* Hero */
.hero{ padding:1.2rem 0 0.4rem 0; }
.hero h1{
  font-family:'Fraunces',serif; font-weight:800; font-size:clamp(2.2rem,5vw,3.6rem);
  line-height:1.05; margin:0; letter-spacing:-0.02em; color:var(--paper);
}
.hero .mark{
  background:linear-gradient(transparent 58%, #FFD84D 58%, #FFD84D 92%, transparent 92%);
  color:#12102B; padding:0 .25em; border-radius:3px;
  -webkit-box-decoration-break:clone; box-decoration-break:clone;
  animation:swipe 900ms ease-out 1 both;
}
@keyframes swipe{ from{ background-size:0% 100%; } to{ background-size:100% 100%; } }
.hero p{ color:var(--muted); font-size:1.08rem; max-width:60ch; margin:.7rem 0 0 0; line-height:1.55; }

/* Progress steps */
.steps{ display:flex; gap:.6rem; margin:1.4rem 0 1.2rem 0; flex-wrap:wrap; }
.step{
  display:flex; align-items:center; gap:.55rem; padding:.45rem .9rem .45rem .5rem;
  border:1px solid var(--ink-3); border-radius:999px; color:var(--muted); font-size:.92rem;
  background:#16143a;
}
.step .dot{
  width:1.5rem; height:1.5rem; border-radius:50%; display:grid; place-items:center;
  background:var(--ink-3); color:var(--paper); font-weight:700; font-size:.8rem;
}
.step.active{ border-color:var(--highlighter); color:var(--paper); }
.step.active .dot{ background:var(--highlighter); color:#12102B; }
.step.done .dot{ background:var(--mint); color:#12102B; }
.step.done{ color:var(--paper); }

/* Cards (Streamlit bordered containers) */
div[data-testid="stVerticalBlockBorderWrapper"]{
  background:var(--ink-2); border:1px solid var(--ink-3)!important; border-radius:16px;
}
div[data-testid="stVerticalBlockBorderWrapper"] p,
div[data-testid="stVerticalBlockBorderWrapper"] li{ font-size:1.02rem; line-height:1.7; max-width:75ch; }
h2, h3{ font-family:'Fraunces',serif!important; color:var(--paper)!important; }

/* Inputs */
.stTextInput input, .stTextArea textarea{
  background:#0F0D26!important; color:var(--paper)!important;
  border:1.5px solid var(--ink-3)!important; border-radius:12px!important; font-size:1rem!important;
}
.stTextInput input:focus, .stTextArea textarea:focus{
  border-color:var(--highlighter)!important; box-shadow:0 0 0 3px #FFD84D33!important;
}

/* Buttons (min 44px tap target) */
.stButton>button, .stDownloadButton>button{
  min-height:2.9rem; border-radius:12px; font-weight:700; border:1.5px solid var(--ink-3);
  background:var(--ink-2); color:var(--paper); transition:transform .12s ease, border-color .12s ease;
}
.stButton>button:hover, .stDownloadButton>button:hover{ border-color:var(--highlighter); color:var(--highlighter); }
.stButton>button:active{ transform:scale(.98); }
.stButton>button[kind="primary"]{ background:var(--highlighter); color:#12102B; border-color:var(--highlighter); }
.stButton>button[kind="primary"]:hover{ background:#FFE680; color:#12102B; }
button:focus-visible{ outline:3px solid var(--highlighter)!important; outline-offset:2px; }

/* Tabs */
.stTabs [data-baseweb="tab-list"]{ gap:.4rem; border-bottom:1px solid var(--ink-3); }
.stTabs [data-baseweb="tab"]{ color:var(--muted); font-weight:700; padding:.7rem 1rem; }
.stTabs [aria-selected="true"]{ color:var(--highlighter)!important; }
.stTabs [data-baseweb="tab-highlight"]{ background:var(--highlighter)!important; }

/* Metrics */
div[data-testid="stMetric"]{
  background:var(--ink-2); border:1px solid var(--ink-3); padding:.8rem 1rem; border-radius:14px;
}
div[data-testid="stMetricLabel"] p{ color:var(--muted)!important; }

/* Chat */
div[data-testid="stChatMessage"]{ background:var(--ink-2); border:1px solid var(--ink-3); border-radius:14px; }

@media (prefers-reduced-motion: reduce){ *{ animation:none!important; transition:none!important; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# 3. SESSION STATE  (the app's memory between clicks)
# ──────────────────────────────────────────────────────────────
DEFAULTS = {
    "transcript": "",
    "video_id": None,
    "sections": None,     # dict with OVERVIEW / SUMMARY / KEY POINTS / CONCLUSION
    "raw_result": "",
    "messages": [],       # follow-up chat history
    "duration_min": None,
}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def reset_all():
    for key, value in DEFAULTS.items():
        st.session_state[key] = value


# ──────────────────────────────────────────────────────────────
# 4. HELPER FUNCTIONS
# ──────────────────────────────────────────────────────────────
def extract_video_id(url: str):
    """Pull the 11-character video ID out of any common YouTube link."""
    patterns = [
        r"(?:v=)([A-Za-z0-9_-]{11})",
        r"youtu\.be/([A-Za-z0-9_-]{11})",
        r"youtube\.com/(?:embed|shorts|live)/([A-Za-z0-9_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def fetch_transcript(video_id: str):
    """Download captions. Returns (text, duration_in_minutes)."""
    preferred = ["en", "en-US", "en-GB", "ur", "hi"]
    try:  # youtube-transcript-api 1.x
        api = YouTubeTranscriptApi()
        try:
            fetched = api.fetch(video_id, languages=preferred)
        except Exception:
            # no preferred language -> take whatever caption track exists
            fetched = next(iter(api.list(video_id))).fetch()
        snippets = [(s.text, s.start) for s in fetched]
    except AttributeError:  # older 0.x versions
        data = YouTubeTranscriptApi.get_transcript(video_id)
        snippets = [(d["text"], d["start"]) for d in data]

    text = " ".join(t for t, _ in snippets)
    text = re.sub(r"\[[^\]]*\]", " ", text)      # remove [Music], [Applause] ...
    text = re.sub(r"\s+", " ", text).strip()
    duration = round(snippets[-1][1] / 60, 1) if snippets else None
    return text, duration


def chunk_text(text: str, size: int = CHUNK_CHARS):
    """Split long text on sentence-ish boundaries."""
    chunks, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if len(current) + len(sentence) > size and current:
            chunks.append(current)
            current = ""
        current += sentence + " "
    if current.strip():
        chunks.append(current.strip())
    return chunks


def ask_groq(client, model, messages, max_tokens=1500, temperature=0.3):
    """Call Groq, and politely wait if the free-tier rate limit is hit."""
    for attempt in range(4):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return response.choices[0].message.content
        except Exception as error:
            message = str(error).lower()
            if ("rate" in message or "429" in message) and attempt < 3:
                st.toast("Free-tier limit reached — waiting 20 seconds, then retrying…", icon="⏳")
                time.sleep(20)
                continue
            raise


def parse_sections(text: str):
    """Split the model's answer into its four labelled parts."""
    parts = re.split(r"^##\s*(OVERVIEW|SUMMARY|KEY POINTS|CONCLUSION)\s*$", text, flags=re.M | re.I)
    sections = {"OVERVIEW": "", "SUMMARY": "", "KEY POINTS": "", "CONCLUSION": ""}
    for i in range(1, len(parts) - 1, 2):
        sections[parts[i].upper()] = parts[i + 1].strip()
    return sections


def summarize(client, model, transcript, detail):
    """Map-reduce: shrink long videos into notes first, then write the final report."""
    chunks = chunk_text(transcript)
    progress = st.progress(0.0, text="Reading the transcript…")

    if len(chunks) == 1:
        material = transcript
    else:
        notes = []
        for i, chunk in enumerate(chunks, start=1):
            progress.progress(i / (len(chunks) + 1), text=f"Taking notes on part {i} of {len(chunks)}…")
            notes.append(
                ask_groq(
                    client, model,
                    [
                        {"role": "system", "content": "You take faithful, compact notes on video transcripts."},
                        {"role": "user", "content": "Write concise bullet-point notes (facts, claims, examples, "
                                                    "numbers, names) for this part of a video transcript:\n\n" + chunk},
                    ],
                    max_tokens=600,
                )
            )
        material = "\n\n".join(notes)[:MATERIAL_CAP]

    progress.progress(0.92, text="Writing your summary…")
    prompt = f"""You are an expert editor. Using ONLY the video content below, write a clean report.
{DETAIL_LEVELS[detail]}

Use EXACTLY these four headings, in this order, each on its own line:
## OVERVIEW
(2-3 sentences: what the video is about, who it is for, and its main takeaway)
## SUMMARY
(a clear, well-written prose summary in short paragraphs)
## KEY POINTS
(a markdown bullet list; start each bullet with a **bold phrase**)
## CONCLUSION
(the final message or recommended next step)

Do not invent facts. Write in plain, friendly English.

VIDEO CONTENT:
{material}"""
    result = ask_groq(
        client, model,
        [{"role": "user", "content": prompt}],
        max_tokens=1600,
    )
    progress.progress(1.0, text="Done!")
    time.sleep(0.4)
    progress.empty()
    return result


def retrieve_context(question: str, transcript: str, top_k: int = 3, size: int = 1500):
    """Tiny keyword search: find the transcript pieces most related to the question."""
    pieces = [transcript[i:i + size] for i in range(0, len(transcript), size)]
    words = {w for w in re.findall(r"[a-zA-Z]{4,}", question.lower())}
    scored = sorted(pieces, key=lambda p: -sum(w in p.lower() for w in words))
    return "\n---\n".join(scored[:top_k])


def answer_question(client, model, question):
    sections = st.session_state.sections or {}
    summary = f"{sections.get('OVERVIEW', '')}\n{sections.get('SUMMARY', '')}"[:3000]
    context = retrieve_context(question, st.session_state.transcript)
    system = (
        "You answer follow-up questions about a YouTube video. Use the summary and transcript excerpts below. "
        "If the answer is not in them, say so honestly instead of guessing. Be clear and concise.\n\n"
        f"VIDEO SUMMARY:\n{summary}\n\nRELEVANT TRANSCRIPT EXCERPTS:\n{context}"
    )
    history = st.session_state.messages[-6:]
    return ask_groq(
        client, model,
        [{"role": "system", "content": system}] + history + [{"role": "user", "content": question}],
        max_tokens=700,
    )


def friendly_error(error: Exception) -> str:
    """Turn technical errors into plain instructions."""
    text = str(error).lower()
    if "transcriptsdisabled" in text or "disabled" in text:
        return "This video has captions turned off. Open the **Paste transcript** tab and paste the text instead."
    if "no transcript" in text or "notranscriptfound" in text:
        return "No captions were found for this video. Try another video, or use **Paste transcript**."
    if "ip" in text and ("block" in text or "ban" in text):
        return "YouTube is blocking requests from this network right now. Use **Paste transcript**, or try again later."
    if "401" in text or "invalid api key" in text:
        return "Groq rejected your API key. Check it in the sidebar and try again."
    if "rate" in text or "429" in text:
        return "You've hit the free Groq limit for now. Wait a minute, or switch to the faster 8B model."
    return f"Something went wrong: {error}"


# ──────────────────────────────────────────────────────────────
# 5. SIDEBAR — CONFIGURATION
# ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    api_key = st.text_input(
        "Groq API key",
        type="password",
        value=os.environ.get("GROQ_API_KEY", ""),
        placeholder="gsk_…",
        help="Free key from console.groq.com → API Keys. It stays in your browser session only.",
    )
    if api_key:
        st.success("Key added", icon="✅")
    else:
        st.info("Paste your free key to begin. Get one at [console.groq.com](https://console.groq.com/keys).", icon="🔑")

    model_label = st.selectbox("AI model", list(MODELS.keys()))
    model = MODELS[model_label]

    detail = st.select_slider("Summary detail", options=list(DETAIL_LEVELS.keys()), value="Standard")

    st.divider()
    if st.button("🗑️ Start over", use_container_width=True):
        reset_all()
        st.rerun()
    st.caption("Tip: the 8B model is faster and has a larger free allowance for long videos.")


# ──────────────────────────────────────────────────────────────
# 6. HERO + PROGRESS STEPS
# ──────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero">
      <h1>Skip the scrubbing. <span class="mark">Get the notes.</span></h1>
      <p>Drop in a YouTube link or a transcript. ClipNotes gives you an overview, a clean summary,
      key points and a conclusion — then lets you ask the video anything.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

has_transcript = bool(st.session_state.transcript)
has_result = bool(st.session_state.sections)
step_state = [
    "done" if has_transcript else "active",
    "done" if has_result else ("active" if has_transcript else ""),
    "active" if has_result else "",
]
labels = ["Add a video", "Read the insights", "Ask follow-ups"]
steps_html = "".join(
    f'<div class="step {step_state[i]}"><span class="dot">{"✓" if step_state[i] == "done" else i + 1}</span>{labels[i]}</div>'
    for i in range(3)
)
st.markdown(f'<div class="steps">{steps_html}</div>', unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# 7. INPUT AREA
# ──────────────────────────────────────────────────────────────
with st.container(border=True):
    tab_link, tab_paste = st.tabs(["🔗 YouTube link", "📋 Paste transcript"])

    with tab_link:
        url = st.text_input(
            "YouTube link",
            placeholder="https://www.youtube.com/watch?v=…",
            label_visibility="collapsed",
        )
        go_link = st.button("✨ Summarize video", type="primary", key="go_link")

    with tab_paste:
        pasted = st.text_area(
            "Transcript",
            height=170,
            placeholder="Paste the full transcript here (YouTube → ⋯ → Show transcript → copy).",
            label_visibility="collapsed",
        )
        go_paste = st.button("✨ Summarize transcript", type="primary", key="go_paste")


# ──────────────────────────────────────────────────────────────
# 8. RUN THE SUMMARIZER
# ──────────────────────────────────────────────────────────────
if go_link or go_paste:
    if not api_key:
        st.error("Add your Groq API key in the sidebar first.", icon="🔑")
    else:
        try:
            if go_link:
                video_id = extract_video_id(url or "")
                if not video_id:
                    st.error("That doesn't look like a YouTube link. Try one like https://www.youtube.com/watch?v=…", icon="🔗")
                    st.stop()
                with st.spinner("Fetching captions from YouTube…"):
                    transcript, duration = fetch_transcript(video_id)
                st.session_state.video_id = video_id
                st.session_state.duration_min = duration
            else:
                transcript = re.sub(r"\s+", " ", pasted or "").strip()
                st.session_state.video_id = None
                st.session_state.duration_min = None

            if len(transcript) < 200:
                st.warning("That's too short to summarize. Please provide at least a few paragraphs.", icon="📝")
                st.stop()

            client = Groq(api_key=api_key)
            result = summarize(client, model, transcript, detail)

            st.session_state.transcript = transcript
            st.session_state.raw_result = result
            st.session_state.sections = parse_sections(result)
            st.session_state.messages = []
            st.rerun()
        except Exception as error:
            st.error(friendly_error(error), icon="⚠️")


# ──────────────────────────────────────────────────────────────
# 9. RESULTS
# ──────────────────────────────────────────────────────────────
if st.session_state.sections:
    sections = st.session_state.sections
    transcript = st.session_state.transcript
    words = len(transcript.split())

    c1, c2, c3 = st.columns(3)
    c1.metric("Transcript length", f"{words:,} words")
    c2.metric("Reading time", f"{max(1, round(words / 220))} min")
    c3.metric("Video length", f"{st.session_state.duration_min} min" if st.session_state.duration_min else "—")

    st.write("")
    tab_insights, tab_chat, tab_text = st.tabs(["📄 Insights", "💬 Ask follow-ups", "📜 Transcript"])

    # ---- Insights ----
    with tab_insights:
        if st.session_state.video_id:
            with st.expander("▶ Watch the video", expanded=False):
                st.video(f"https://www.youtube.com/watch?v={st.session_state.video_id}")

        if not any(sections.values()):
            st.markdown(st.session_state.raw_result)  # fallback if formatting was unexpected
        else:
            with st.container(border=True):
                st.markdown("### 🧭 Overview")
                st.markdown(sections["OVERVIEW"])
            with st.container(border=True):
                st.markdown("### 📝 Summary")
                st.markdown(sections["SUMMARY"])
            with st.container(border=True):
                st.markdown("### 🔑 Key points")
                st.markdown(sections["KEY POINTS"])
            with st.container(border=True):
                st.markdown("### 🏁 Conclusion")
                st.markdown(sections["CONCLUSION"])

        export = (
            "# Video notes\n\n"
            + "\n\n".join(f"## {k.title()}\n{v}" for k, v in sections.items() if v)
        )
        st.download_button("⬇️ Download notes (.md)", export, file_name="video_notes.md", mime="text/markdown")

    # ---- Follow-up chat ----
    with tab_chat:
        if not st.session_state.messages:
            st.caption("Not sure what to ask? Try one of these:")
            q1, q2, q3 = st.columns(3)
            suggestion = None
            if q1.button("What are the main arguments?", use_container_width=True):
                suggestion = "What are the main arguments made in this video?"
            if q2.button("Explain it like I'm 12", use_container_width=True):
                suggestion = "Explain the core idea of this video like I'm 12 years old."
            if q3.button("What should I do next?", use_container_width=True):
                suggestion = "Based on this video, what actionable steps should I take?"
        else:
            suggestion = None

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input("Ask anything about this video…") or suggestion
        if question:
            if not api_key:
                st.error("Add your Groq API key in the sidebar first.", icon="🔑")
            else:
                st.session_state.messages.append({"role": "user", "content": question})
                with st.chat_message("user"):
                    st.markdown(question)
                with st.chat_message("assistant"):
                    with st.spinner("Searching the video…"):
                        try:
                            reply = answer_question(Groq(api_key=api_key), model, question)
                        except Exception as error:
                            reply = "⚠️ " + friendly_error(error)
                    st.markdown(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})

    # ---- Raw transcript ----
    with tab_text:
        st.text_area("Full transcript", transcript, height=360, label_visibility="collapsed")
