"""RAG Lupa: audita un chatbot RAG probando distintas configuraciones."""
import argparse
import sys
import time
import uuid
from pathlib import Path

import mlflow
import pandas as pd
from dotenv import load_dotenv

from metricas import acierta, contiene
from preguntas import PREGUNTAS

CONFIGS = {  # nombre: (chunk_size, overlap, k)
    "actual": (1000, 200, 4),
    "pequenos": (300, 50, 4),
    "pequenos_k8": (300, 50, 8),
    "medianos_k2": (600, 100, 2),
}

JUEZ = """Responde solo SI o NO. ¿Todas las afirmaciones de la RESPUESTA
están respaldadas por el CONTEXTO? Decir que no hay información cuenta como SI.
CONTEXTO:
{contexto}
RESPUESTA:
{respuesta}"""


def evalua(nombre, size, overlap, k):
    # Se importan aquí porque viven en el repo del chatbot (--bot)
    from langchain_chroma import Chroma
    from langchain_openai import ChatOpenAI
    from config import settings
    from ingestion import get_embedding_model, load_documents, split_documents
    from rag_chain import ask, build_rag_chain

    settings.k_retrieval = k
    chunks = split_documents(load_documents(), size, overlap)
    # Índice temporal en memoria: no toca la base vectorial del bot
    store = Chroma.from_documents(
        chunks, get_embedding_model(), collection_name=f"lupa-{uuid.uuid4().hex}"
    )
    chain = build_rag_chain(store)
    juez = ChatOpenAI(model=settings.openai_model, temperature=0)

    filas = []
    for tipo, pregunta, valores in PREGUNTAS:
        inicio = time.perf_counter()
        respuesta, docs = ask(pregunta, chain)
        latencia = time.perf_counter() - inicio
        contexto = "\n---\n".join(d.page_content for d in docs)
        veredicto = juez.invoke(JUEZ.format(contexto=contexto, respuesta=respuesta))
        filas.append({
            "config": nombre, "tipo": tipo, "pregunta": pregunta,
            "respuesta": respuesta, "contexto": contexto,
            "acierto": acierta(tipo, respuesta, valores),
            "recuperado": contiene(contexto, valores) if valores else None,
            "fiel": veredicto.content.strip().upper().startswith("S"),
            "latencia_s": round(latencia, 2),
        })
    return filas


def resume(df):
    res = df.groupby("config")[["acierto", "recuperado", "fiel", "latencia_s"]].agg(
        lambda s: s.dropna().astype(float).mean()
    )
    for tipo in df["tipo"].unique():
        res[f"acierto_{tipo}"] = df[df.tipo == tipo].groupby("config")["acierto"].mean()
    return res.astype(float).round(3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bot", default="../chatbot-rag-vehiculos", help="ruta al chatbot")
    p.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    p.add_argument("--min-acierto", type=float, help="falla si la config 'actual' baja de aquí")
    args = p.parse_args()

    load_dotenv(".env")
    app = Path(args.bot).resolve() / "app"
    if not app.is_dir():
        sys.exit(f"No encuentro el chatbot en {app}")
    sys.path.insert(0, str(app))

    df = pd.DataFrame([f for c in args.configs for f in evalua(c, *CONFIGS[c])])
    res = resume(df)
    df.to_csv("resultados.csv", index=False)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("rag-lupa")
    for nombre, fila in res.iterrows():
        with mlflow.start_run(run_name=nombre):
            size, overlap, k = CONFIGS[nombre]
            mlflow.log_params({"chunk_size": size, "overlap": overlap, "k": k})
            mlflow.log_metrics(fila.dropna().to_dict())

    print(res.T.to_string())
    if args.min_acierto is not None:
        if "actual" not in res.index or res.loc["actual", "acierto"] < args.min_acierto:
            sys.exit("Calidad por debajo del mínimo")


if __name__ == "__main__":
    main()
