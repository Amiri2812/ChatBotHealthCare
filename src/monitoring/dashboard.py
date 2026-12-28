"""Tableau de bord : agrégats uniquement, aucune conversation."""
import os

import requests
import streamlit as st

from metrics import summarize

BACKEND_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
TOKEN = os.environ.get("CHAT_METRICS_TOKEN", "")

st.set_page_config(page_title="Monitoring ChatBot HealthCare", page_icon="📊")
st.title("Monitoring du chatbot")
st.button("Actualiser")

if len(TOKEN) < 32:
    st.error("Définissez CHAT_METRICS_TOKEN (32 caractères minimum), comme pour le backend.")
    st.stop()

try:
    response = requests.get(f"{BACKEND_URL}/api/metrics", timeout=10,
                            headers={"Authorization": f"Bearer {TOKEN}"})
    response.raise_for_status()
except requests.HTTPError:
    st.error(f"Le backend a refusé la demande (code {response.status_code}). "
             "Vérifiez que le jeton est identique des deux côtés.")
    st.stop()
except requests.RequestException:
    st.error("Backend injoignable. Vérifiez qu'il est démarré.")
    st.stop()

values = summarize(response.json())
first, second = st.columns(2)
first.metric("Requêtes", values["requests"])
second.metric("Latence moyenne", f"{values['latency_ms']:.0f} ms")
first.metric("Taux d'erreur", f"{values['error_rate']:.1f} %")
second.metric("Taux d'abstention", f"{values['abstention_rate']:.1f} %")
first.metric("Urgences détectées", values["emergencies"])

if values["by_status"]:
    st.subheader("Requêtes par statut")
    st.bar_chart(values["by_status"])
else:
    st.info("Aucune requête pour le moment. Posez une question dans le chatbot, puis actualisez.")
st.caption("Les compteurs repartent à zéro quand le backend redémarre.")
