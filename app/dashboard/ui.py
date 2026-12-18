"""Look of the dashboard: one stylesheet and small HTML building blocks.

Streamlit's own widgets (inputs, buttons, toggles, tabs) are kept and restyled with CSS;
cards, status pills and tables are plain HTML because Streamlit has no coloured pills.
Every value that comes from the database or the user goes through `esc()`, so a name
typed at registration can never inject HTML into the page.
"""
from __future__ import annotations

import zlib
from html import escape

import streamlit as st

PRIMARY = "#1d3ec4"

CSS = """
<style>
:root { --fa-primary: #1d3ec4; --fa-border: #e6e4f2; --fa-muted: #6b6b80; --fa-bg: #f7f6fd; }
.stApp { background: var(--fa-bg); }
.block-container { padding-top: 2.2rem; max-width: 1180px; }
h1 { font-weight: 800 !important; letter-spacing: -0.02em; padding-bottom: 0 !important; }
[data-testid="stCaptionContainer"] { color: var(--fa-muted); }

/* sidebar */
[data-testid="stSidebar"] { background: #f3f2fb; border-right: 1px solid var(--fa-border); }
[data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] { min-height: calc(100vh - 7rem); }
[data-testid="stSidebarUserContent"] [data-testid="stElementContainer"]:has(.fa-footer) { margin-top: auto; }
.fa-brand { display: flex; align-items: center; gap: .6rem; font-weight: 700; font-size: 1.02rem; margin: .2rem 0 1rem; }
.fa-logo { width: 34px; height: 34px; border-radius: 9px; background: var(--fa-primary); color: #fff;
           display: inline-flex; align-items: center; justify-content: center; }
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stRadio"]),
[data-testid="stSidebar"] [data-testid="stRadio"], [data-testid="stSidebar"] [data-testid="stRadioGroup"],
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div { width: 100% !important; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: .2rem; width: 100%; align-items: stretch; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] { width: 100%; margin: 0; padding: .55rem .75rem;
           border-radius: 10px; cursor: pointer; box-sizing: border-box; margin: 0 !important; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child { display: none; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover { background: #e9e7f8; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] { background: var(--fa-primary); }
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p,
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] span { color: #fff !important; font-weight: 600; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] p { font-size: .9rem; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] p span[role="img"] { margin-right: .35rem; font-size: 18px; }
.fa-footer { border: 1px solid var(--fa-border); background: #fff; border-radius: 12px; padding: .7rem .8rem;
             font-size: .78rem; color: var(--fa-muted); display: flex; gap: .45rem; }

/* icons: the Material Symbols font Streamlit already ships */
.fa-icon { font-family: 'Material Symbols Rounded'; font-weight: normal; font-style: normal; font-size: 20px;
           line-height: 1; display: inline-block; -webkit-font-smoothing: antialiased; vertical-align: middle; }

/* cards and panels */
.fa-cards { display: grid; gap: .9rem; margin: .4rem 0 1rem; }
.fa-card { background: #fff; border: 1px solid var(--fa-border); border-radius: 14px; padding: 1rem 1.1rem; }
.fa-card-top { display: flex; justify-content: space-between; align-items: center; font-size: .85rem;
               font-weight: 600; color: #2a2a3d; }
.fa-card-top .fa-icon { color: var(--fa-primary); font-size: 19px; }
.fa-card-body { display: flex; justify-content: space-between; align-items: flex-end; margin-top: .55rem; }
.fa-value { font-size: 2.1rem; font-weight: 800; line-height: 1; color: #15152a; }
.fa-sub { font-size: .78rem; color: var(--fa-muted); }
.fa-bar { height: 5px; background: #ecebf5; border-radius: 4px; margin-top: .7rem; overflow: hidden; }
.fa-bar > div { height: 100%; background: #0f6b5c; border-radius: 4px; }
.fa-panel { background: #fff; border: 1px solid var(--fa-border); border-radius: 14px; overflow-x: auto; margin-bottom: 1rem; }
.fa-panel-head { display: flex; justify-content: space-between; align-items: center; margin: .6rem 0 .5rem; }
.fa-panel-head h3 { margin: 0; padding: 0; font-size: 1.2rem; font-weight: 700; }
.fa-badge { background: #ecebf5; color: #3c3c55; font-size: .72rem; font-weight: 600; padding: .15rem .55rem; border-radius: 999px; }
.fa-panel-foot { display: flex; justify-content: space-between; padding: .65rem 1rem; background: #f6f5fc;
                 border-top: 1px solid var(--fa-border); font-size: .8rem; color: #3c3c55; }

/* tables */
table.fa-table { width: 100%; border-collapse: collapse; font-size: .86rem; margin: 0 !important; border: none !important; }
table.fa-table th, table.fa-table td { border-left: none !important; border-right: none !important; border-top: none !important; }
.fa-panel [data-testid="stMarkdownContainer"], .fa-panel p { margin: 0; }
table.fa-table th { text-align: left; font-weight: 600; font-size: .76rem; color: #4a4a60; background: #f6f5fc;
                    padding: .65rem 1rem; border-bottom: 1px solid var(--fa-border); }
table.fa-table td { padding: .7rem 1rem; border-bottom: 1px solid #f0eff7; color: #1f1f33; }
table.fa-table tr:last-child td { border-bottom: none; }
table.fa-table .num { text-align: right; font-family: ui-monospace, Consolas, monospace; }
table.fa-table th.num { font-family: inherit; }
table.fa-table .mono { font-family: ui-monospace, Consolas, monospace; font-size: .8rem; color: #3c3c55;
                       white-space: nowrap; }
table.fa-table .muted { color: #6f6fa0; }
.fa-person { display: inline-flex; align-items: center; gap: .55rem; white-space: nowrap; }
.fa-avatar { width: 28px; height: 28px; border-radius: 50%; color: #fff; font-size: .7rem; font-weight: 700;
             display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0; letter-spacing: .02em; }
.fa-pill { display: inline-flex; align-items: center; gap: .3rem; padding: .12rem .55rem; border-radius: 999px;
           font-size: .74rem; font-weight: 600; white-space: nowrap; }
.fa-pill::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: currentColor; }
.fa-green { background: #e3f7ea; color: #13803d; }
.fa-amber { background: #fdf1d6; color: #9a6400; }
.fa-red { background: #fde3e3; color: #b42323; }
.fa-blue { background: #e7ebfb; color: var(--fa-primary); }
.fa-grey { background: #ecebf5; color: #55556b; }
.fa-empty { padding: 1.4rem 1rem; color: var(--fa-muted); font-size: .88rem; text-align: center; }

/* banners and chips */
.fa-banner { display: flex; justify-content: space-between; align-items: center; gap: .6rem; padding: .8rem 1rem;
             border-radius: 12px; font-size: .9rem; margin: .2rem 0 1rem; }
.fa-banner.warn { background: #fdf3d3; border: 1px solid #f1dc94; color: #7a5300; }
.fa-banner.info { background: #e6f2fb; border: 1px solid #bcdcf3; color: #20507a; }
.fa-banner a { color: inherit; font-weight: 700; text-decoration: underline; white-space: nowrap; }
.fa-chips { display: flex; flex-wrap: wrap; gap: .4rem; margin: .1rem 0 .3rem; }
.fa-chip { border: 1px solid var(--fa-border); background: #fff; border-radius: 999px; padding: .15rem .6rem;
           font-size: .74rem; color: #3c3c55; }
.fa-chip code { background: none; padding: 0; font-size: .74rem; }
.fa-right { display: flex; justify-content: flex-end; align-items: center; height: 100%; padding-top: .9rem; }

/* guideline list and camera placeholder */
.fa-guides h4 { margin: 0 0 .6rem; font-size: 1rem; display: flex; gap: .4rem; align-items: center; }
.fa-guides ul { list-style: none; padding: 0; margin: 0 0 1rem; }
.fa-guides li { display: flex; gap: .45rem; font-size: .84rem; color: #3c3c55; margin-bottom: .5rem; }
.fa-guides li .fa-icon { color: #13803d; font-size: 18px; }
.fa-target { display: flex; justify-content: space-between; border: 1px solid var(--fa-border); border-radius: 10px;
             padding: .6rem .8rem; font-size: .82rem; background: #faf9fe; }
.fa-placeholder { border: 1.5px dashed #d9d7ea; border-radius: 12px; background: #faf9fe; padding: 3rem 1rem 1rem;
                  text-align: center; color: var(--fa-muted); font-size: .86rem; }
.fa-placeholder .fa-round { width: 46px; height: 46px; border-radius: 50%; background: #fff; border: 1px solid var(--fa-border);
                            display: inline-flex; align-items: center; justify-content: center; margin-bottom: .6rem; }
.fa-placeholder b { display: block; color: #1f1f33; font-size: .98rem; margin-bottom: .2rem; }

/* Streamlit widgets */
[data-testid="stForm"], [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] .fa-card-marker) {
    background: #fff; border: 1px solid var(--fa-border) !important; border-radius: 14px; }
.stTextInput input, [data-baseweb="select"] > div, .stDateInput input { background: #f6f5fc; }
input[aria-label="Search by name"] { padding-left: 2.1rem;
    background: #fff url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='%236b6b80' stroke-width='2'%3E%3Ccircle cx='11' cy='11' r='7'/%3E%3Cpath d='m20 20-3.5-3.5'/%3E%3C/svg%3E") no-repeat .75rem center; }
.stTabs [data-baseweb="tab"] { font-weight: 600; }
</style>
"""


def esc(value) -> str:
    return escape(str(value))


def icon(name: str) -> str:
    return f'<span class="fa-icon">{esc(name)}</span>'


def html(markup: str, slot=st) -> None:
    slot.markdown(markup, unsafe_allow_html=True)


def inject_css() -> None:
    html(CSS)


def sidebar_brand() -> None:
    html(f'<div class="fa-brand"><span class="fa-logo">{icon("face")}</span>Face Attendance</div>')


def sidebar_footer() -> None:
    html(f'<div class="fa-footer">{icon("shield")}<span>Basic liveness check, not production-grade '
         "anti-spoofing.</span></div>")


def pill(text: str) -> str:
    colour = {"Present": "green", "Known": "green", "Unknown": "amber", "Liveness failed": "red",
              "Checking": "blue", "Granted": "green", "Denied": "red", "Checking...": "blue"}.get(text, "grey")
    return f'<span class="fa-pill fa-{colour}">{esc(text)}</span>'


def cards(items: list[dict]) -> None:
    """items: {label, value, icon, sub?, bar? (0-1), bar_label?}"""
    parts = []
    for it in items:
        bar = ""
        if it.get("bar") is not None:
            bar = f'<div class="fa-bar"><div style="width:{max(0.0, min(1.0, it["bar"])) * 100:.0f}%"></div></div>'
        parts.append(
            f'<div class="fa-card"><div class="fa-card-top"><span>{esc(it["label"])}</span>{icon(it["icon"])}</div>'
            f'<div class="fa-card-body"><span class="fa-value">{esc(it["value"])}</span>'
            f'<span class="fa-sub">{esc(it.get("sub", ""))}</span></div>{bar}</div>')
    html(f'<div class="fa-cards" style="grid-template-columns:repeat({len(items)},1fr)">{"".join(parts)}</div>')


def banner(kind: str, text: str, link_text: str = "", link_page: str = "") -> None:
    link = ""
    if link_text:
        link = f'<a href="?page={esc(link_page).replace(" ", "+")}" target="_self">{esc(link_text)} &rarr;</a>'
    symbol = "warning" if kind == "warn" else "info"
    html(f'<div class="fa-banner {kind}"><span>{icon(symbol)} {esc(text)}</span>{link}</div>')


def panel_head(title: str, badge: str = "") -> None:
    badge_html = f'<span class="fa-badge">{esc(badge)}</span>' if badge else ""
    html(f'<div class="fa-panel-head"><h3>{esc(title)}</h3>{badge_html}</div>')


AVATAR_COLOURS = ("#1d3ec4", "#0f6b5c", "#8a3ffc", "#b4531f", "#a3216b", "#2b7a9e", "#5b6b12", "#6941c6")


def avatar(name: str) -> str:
    """A coloured circle with the person's initials: recognisable at a glance without storing
    any face image. The colour is derived from the name, so it is the same on every page."""
    if name == "Unknown Person":
        initials, colour = "?", "#9a9ab0"
    elif name == "(deleted user)":
        initials, colour = "&ndash;", "#c4c4d4"
    else:
        words = name.split()
        initials = esc("".join(w[0] for w in (words[:1] + words[1:][-1:])).upper())
        colour = AVATAR_COLOURS[zlib.crc32(name.encode("utf-8")) % len(AVATAR_COLOURS)]
    return f'<span class="fa-avatar" aria-hidden="true" style="background:{colour}">{initials}</span>'


NUMERIC = {"Similarity"}
MONO = {"Date", "Time", "Employee ID", "Registered"}
PILLS = {"Status", "Result", "Access"}


def table(rows: list[dict], empty: str, name: str, foot: tuple[str, str] | None = None, slot=st) -> None:
    """An HTML table in a white panel. `name` marks it for tests (data-table attribute)."""
    if rows:
        cols = list(rows[0])
        head = "".join(f'<th class="{"num" if c in NUMERIC else ""}">{esc(c)}</th>' for c in cols)
        body = []
        for r in rows:
            cells = []
            for c in cols:
                v = r[c]
                if c in NUMERIC:
                    cells.append(f'<td class="num">{v:.2f}</td>' if isinstance(v, (int, float)) else f"<td>{esc(v)}</td>")
                elif c in PILLS:
                    cells.append(f"<td>{pill(str(v))}</td>")
                elif c in MONO:
                    cells.append(f'<td class="mono">{esc(v)}</td>')
                elif c == "Name" and v in ("Unknown Person", "(deleted user)"):
                    cells.append(f'<td class="muted"><span class="fa-person">{avatar(v)}{esc(v)}</span></td>')
                elif c == "Name" and v and v != "Checking...":
                    cells.append(f'<td><span class="fa-person">{avatar(v)}{esc(v)}</span></td>')
                else:
                    cells.append(f"<td>{esc(v) if v not in ('', None) else '&mdash;'}</td>")
            body.append(f"<tr>{''.join(cells)}</tr>")
        content = f'<table class="fa-table" data-table="{esc(name)}"><thead><tr>{head}</tr></thead>' \
                  f'<tbody>{"".join(body)}</tbody></table>'
    else:
        content = f'<div class="fa-empty" data-table="{esc(name)}">{esc(empty)}</div>'
    footer = ""
    if foot:
        footer = f'<div class="fa-panel-foot"><span>{esc(foot[0])}</span><span>{esc(foot[1])}</span></div>'
    html(f'<div class="fa-panel">{content}{footer}</div>', slot)
