from pathlib import Path

import streamlit as st

import api_client
from components import LOGO, pulse, show_message
from translations import TEXTS

LANGUAGES = {None: "Auto", "fr": "Français", "en": "English", "ar": "العربية"}

st.set_page_config(page_title="ChatBot HealthCare", page_icon=LOGO)
assets = Path(__file__).parent / "assets"
css = assets / "style.css"
st.markdown(f"<style>{css.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

state = st.session_state
state.setdefault("messages", [])
state.setdefault("session", None)


def reset():
    if state.session:
        try:
            api_client.delete_history(state.session)
        except api_client.ApiError:
            pass  # La session expire seule côté serveur.
    state.session = None
    state.messages = []


st.logo(LOGO, size="large")

with st.sidebar:
    language = st.selectbox("Langue / Language / اللغة", list(LANGUAGES),
                            format_func=LANGUAGES.get)
    ui = language or "fr"
    texts = TEXTS[ui]
    # Changer le consentement démarre une nouvelle session.
    remember = st.toggle(texts["remember"], key="remember", on_change=reset)
    st.button(texts["new"], on_click=reset)

if ui == "ar":  # Toute la page de droite à gauche.
    st.markdown('<style>[data-testid="stMain"], [data-testid="stSidebarContent"] '
                '{direction: rtl; text-align: right;}</style>', unsafe_allow_html=True)

header = st.empty()
header.markdown(pulse(), unsafe_allow_html=True)
st.title(texts["name"])
st.markdown(texts["intro"])
st.caption(texts["disclaimer"])

for index, message in enumerate(state.messages):
    show_message(message, index)


def ask(question):
    """Envoie la question, avec un nouvel essai si la session a expiré."""
    for attempt in range(2):
        if state.session is None:
            state.session = api_client.create_session(remember)
        try:
            return api_client.send_message(state.session, question, language)
        except api_client.ApiError as error:
            if error.code != "session" or attempt:
                raise
            state.session = None


selected = None
if not state.messages:
    columns = st.columns(2)
    for i, (label, example) in enumerate(texts["topics"]):
        if columns[i % 2].button(label, help=example, width="stretch"):
            selected = example

typed = st.chat_input(texts["placeholder"], max_chars=8000)
if question := typed or selected:
    user_message = {"role": "user", "content": question, "language": ui}
    show_message(user_message, len(state.messages))
    header.markdown(pulse(fast=True), unsafe_allow_html=True)
    try:
        with st.spinner(texts["loading"]):
            reply = ask(question)
    except api_client.ApiError as error:
        header.markdown(pulse(), unsafe_allow_html=True)
        st.error(texts[error.code])
    else:
        user_message["language"] = reply["language"]
        state.messages += [user_message, {
            "role": "assistant", "content": reply["answer"],
            "language": reply["language"], "status": reply["status"],
            "sources": reply["sources"],
        }]
        st.rerun()
