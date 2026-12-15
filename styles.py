"""Visual identity: CSS, fonts and small HTML helpers for the dashboard."""
import streamlit as st

INK = "#14213D"
MUTED = "#5B6780"
LINE = "#E3E7EF"
BLUE = "#2D5FA8"
AMBER = "#E39B2D"
TEAL = "#2A9D8F"
GOLD = "#E9B949"
VIOLET = "#8E7CC3"
CORAL = "#D9604C"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Newsreader:opsz,wght@6..72,500;6..72,600&display=swap');

html, body, [class*="css"], .stApp {{ font-family: 'IBM Plex Sans', sans-serif; }}
h1, h2, h3 {{ font-family: 'Newsreader', Georgia, serif !important; color: {INK}; letter-spacing: -0.01em; }}
h2 {{ font-size: 1.55rem !important; margin-top: 1.6rem !important; }}
h3 {{ font-size: 1.2rem !important; }}

/* Chrome: hide Streamlit's default menu/footer but keep the sidebar toggle */
#MainMenu, footer {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2rem; padding-bottom: 4rem; max-width: 1280px; }}

/* Sidebar */
section[data-testid="stSidebar"] {{ border-right: 1px solid #0c1630; }}
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {{ color: #F4F6FB; font-family: 'IBM Plex Sans', sans-serif !important; }}
.brand {{ display:flex; gap:.75rem; align-items:center; padding:.2rem 0 1rem 0; border-bottom:1px solid rgba(255,255,255,.12); margin-bottom:1rem; }}
.brand-mark {{ width:38px; height:38px; border-radius:9px; background:linear-gradient(135deg,#F2B84B,#E39B2D);
  display:flex; align-items:center; justify-content:center; font-family:'Newsreader',serif; font-weight:600; font-size:1.25rem; color:{INK}; }}
.brand-name {{ font-weight:600; font-size:1.02rem; line-height:1.15; color:#fff; }}
.brand-sub {{ font-size:.76rem; color:#9DB0D3; }}
.side-label {{ font-size:.82rem; font-weight:600; color:#F2B84B; margin:1.1rem 0 .35rem 0; }}
.status {{ font-size:.8rem; color:#C5D1EA; background:rgba(255,255,255,.06); border-left:3px solid #F2B84B;
  padding:.45rem .6rem; border-radius:4px; margin:.35rem 0 .6rem 0; }}
.status.ok {{ border-left-color:#4CC9A7; }}
.status.warn {{ border-left-color:#F2B84B; }}

/* Hero */
.hero {{ background:{INK}; border-radius:14px; padding:1.9rem 2.2rem; color:#fff; margin-bottom:1.4rem;
  background-image: radial-gradient(1200px 260px at 100% 0%, rgba(242,184,75,.18), transparent 60%); }}
.hero h1 {{ color:#fff !important; font-size:2.25rem !important; margin:0 0 .35rem 0; padding:0; line-height:1.15; }}
.hero p {{ color:#B9C6E2; margin:0; max-width:760px; font-size:1rem; line-height:1.55; }}
.hero .meta {{ margin-top:1rem; display:flex; flex-wrap:wrap; gap:.5rem; }}
.chip {{ font-size:.78rem; padding:.22rem .65rem; border-radius:999px; background:rgba(255,255,255,.1); color:#DCE4F5; border:1px solid rgba(255,255,255,.14); }}

/* Metrics */
[data-testid="stMetric"] {{ background:#fff; border:1px solid {LINE}; border-left:4px solid {BLUE}; border-radius:8px; padding:.85rem 1rem; }}
[data-testid="stMetricLabel"] p {{ color:{MUTED}; font-size:.82rem; }}
[data-testid="stMetricValue"] {{ font-family:'Newsreader',serif; color:{INK}; font-size:1.8rem; }}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {{ gap:.25rem; border-bottom:1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ height:auto; padding:.65rem 1.1rem; font-weight:500; color:{MUTED}; }}
.stTabs [aria-selected="true"] {{ color:{INK} !important; font-weight:600; }}

/* Section intro + callouts */
.section-intro {{ color:{MUTED}; font-size:.95rem; margin:-.2rem 0 1rem 0; max-width:820px; line-height:1.55; }}
.callout {{ background:#fff; border:1px solid {LINE}; border-left:4px solid {TEAL}; border-radius:8px; padding:.8rem 1.1rem; margin:.6rem 0 1.1rem 0; color:{INK}; font-size:.93rem; line-height:1.55; }}
.callout.note {{ border-left-color:{AMBER}; }}
.callout.info {{ border-left-color:{BLUE}; }}
.callout b {{ color:{INK}; }}
.caption {{ color:{MUTED}; font-size:.82rem; margin-top:-.4rem; }}

[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {{ border:1px solid {LINE}; border-radius:10px; background:#fff; padding:.35rem; }}
[data-testid="stMain"] div[data-testid="stExpander"] {{ background:#fff; border:1px solid {LINE}; border-radius:10px; }}
section[data-testid="stSidebar"] div[data-testid="stExpander"] {{ background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.16); border-radius:8px; }}
section[data-testid="stSidebar"] div[data-testid="stExpander"] summary p {{ color:#E6EBF5; font-size:.9rem; }}
.footer {{ color:{MUTED}; font-size:.8rem; text-align:center; margin-top:3rem; padding-top:1rem; border-top:1px solid {LINE}; }}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title, subtitle, chips):
    chip_html = "".join(f'<span class="chip">{c}</span>' for c in chips)
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p><div class="meta">{chip_html}</div></div>',
        unsafe_allow_html=True,
    )


def section(title, intro=None):
    st.markdown(f"## {title}")
    if intro:
        st.markdown(f'<div class="section-intro">{intro}</div>', unsafe_allow_html=True)


def callout(text, kind="teal"):
    cls = {"teal": "", "note": " note", "info": " info"}[kind]
    st.markdown(f'<div class="callout{cls}">{text}</div>', unsafe_allow_html=True)


def sidebar_brand(name, sub):
    st.markdown(
        f'<div class="brand"><div class="brand-mark">S</div>'
        f'<div><div class="brand-name">{name}</div><div class="brand-sub">{sub}</div></div></div>',
        unsafe_allow_html=True,
    )


def side_label(text):
    st.markdown(f'<div class="side-label">{text}</div>', unsafe_allow_html=True)


def status(text, kind="ok"):
    st.markdown(f'<div class="status {kind}">{text}</div>', unsafe_allow_html=True)
