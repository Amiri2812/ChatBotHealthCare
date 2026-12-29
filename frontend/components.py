import base64
from pathlib import Path

import streamlit as st

from translations import TEXTS

LOGO = str(Path(__file__).parent / "assets" / "logo.svg")
PATH = "M0 40H170l18-24 24 50 20-38 14 12H420l18-24 24 50 20-38 14 12H700"


def pulse(fast=False):
    """Ligne de pouls animée, plus rapide pendant la recherche."""
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 80">
<style>.p{{stroke-dasharray:240 760;animation:m {'0.9s' if fast else '3.5s'} linear infinite}}
@keyframes m{{from{{stroke-dashoffset:1000}}to{{stroke-dashoffset:0}}}}
@media (prefers-reduced-motion:reduce){{.p{{animation:none;stroke-dasharray:none}}}}</style>
<g fill="none" stroke="#2DD4BF" stroke-linejoin="round">
<path d="{PATH}" stroke-width="2" opacity=".25"/>
<path class="p" pathLength="1000" d="{PATH}" stroke-width="4"/></g></svg>"""
    data = base64.b64encode(svg.encode()).decode()
    return f'<img alt="" style="width:100%" src="data:image/svg+xml;base64,{data}">'


def show_message(message, index):
    language = message.get("language", "fr")
    texts = TEXTS[language]
    status = message.get("status")
    sources = message.get("sources", [])
    if status == "emergency":
        kind = "danger"
    elif status in ("insufficient_evidence", "out_of_scope", "error"):
        kind = "warn"
    else:
        kind = "ok" if sources else "plain"
    direction = "rtl" if language == "ar" else "ltr"
    avatar = LOGO if message["role"] == "assistant" else None
    with st.chat_message(message["role"], avatar=avatar):
        with st.container(key=f"msg_{kind}_{direction}_{index}"):
            if kind == "danger":
                st.markdown(f"**🚨 {texts['emergency']}**")
            elif kind == "warn":
                st.markdown(f"**⚠️ {texts[status]}**")
            elif kind == "ok":
                st.markdown(f"**✅ {texts['verified']}**")
            st.markdown(message["content"])
            for i, source in enumerate(sources):
                with st.container(border=True):
                    st.caption(source["source"])
                    if source["url"].startswith(("https://", "http://")):
                        st.link_button(source["title"], source["url"], key=f"src_{index}_{i}")
                    else:
                        st.text(source["title"])
