import streamlit as st

from translations import TEXTS


def show_message(message, index):
    language = message.get("language", "fr")
    texts = TEXTS[language]
    with st.chat_message(message["role"]):
        # La clé "rtl..." crée la classe CSS utilisée pour l'arabe.
        direction = "rtl" if language == "ar" else "ltr"
        with st.container(key=f"{direction}_{index}"):
            status = message.get("status")
            if status == "emergency":
                st.error(f"**{texts['emergency']}**\n\n{message['content']}")
            else:
                if status in ("insufficient_evidence", "out_of_scope", "error"):
                    st.warning(texts[status])
                st.markdown(message["content"])
            if message.get("sources"):
                st.caption(texts["sources"])
                for i, source in enumerate(message["sources"]):
                    label = f"{source['title']} ({source['source']})"
                    if source["url"].startswith(("https://", "http://")):
                        st.link_button(label, source["url"], key=f"src_{index}_{i}")
                    else:
                        st.text(label)
