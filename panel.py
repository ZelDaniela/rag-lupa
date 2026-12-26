import pandas as pd
import streamlit as st

from lupa import resume

st.set_page_config(page_title="RAG Lupa", page_icon="🔍", layout="wide")
st.title("🔍 RAG Lupa")

try:
    df = pd.read_csv("resultados.csv")
except FileNotFoundError:
    st.info("Aún no hay resultados. Ejecuta primero: python lupa.py")
    st.stop()

res = resume(df)
st.subheader("Comparativa de configuraciones")
st.dataframe(res, use_container_width=True)
st.bar_chart(res[["acierto", "recuperado", "fiel"]], stack=False)

st.subheader("Lupa sobre los fallos")
config = st.selectbox("Configuración", df.config.unique())
fallos = df[(df.config == config) & (~df.acierto | ~df.fiel)]
st.caption(f"{len(fallos)} preguntas para revisar")
for _, f in fallos.iterrows():
    with st.expander(f"[{f.tipo}] {f.pregunta}"):
        st.write(f.respuesta)
        st.code(f.contexto, language=None, wrap_lines=True)
