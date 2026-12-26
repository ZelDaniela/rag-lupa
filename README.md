# 🔍 RAG Lupa

¿Tu chatbot RAG acierta, o solo suena convincente? RAG Lupa audita
[chatbot-rag-vehiculos](https://github.com/ZelDaniela/chatbot-rag-vehiculos)
con 22 preguntas y compara configuraciones de chunking y recuperación.

| Tipo | Qué comprueba |
|------|---------------|
| dato | Extrae un valor concreto |
| comparacion | Combina información de varios modelos |
| conflicto | Avisa de los dos valores cuando los documentos se contradicen |
| trampa | Reconoce que no lo sabe |

**Métricas:** acierto, recuperación (el dato estaba en el contexto), fidelidad
(juez LLM) y latencia. Cada ejecución queda registrada en MLflow.

## Uso

```bash
git clone https://github.com/ZelDaniela/chatbot-rag-vehiculos
git clone https://github.com/ZelDaniela/rag-lupa && cd rag-lupa
python -m venv .venv && source .venv/bin/activate
pip install -r ../chatbot-rag-vehiculos/requirements.txt -r requirements.txt
cp .env.example .env   # añade tu clave
python lupa.py
streamlit run panel.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Limitaciones

- El acierto se mide buscando valores en el texto: es barato y reproducible,
  pero puede dar falsos positivos. Conviene revisar respuestas a mano.
- El juez usa el mismo modelo que el chatbot.
- El corpus es muy pequeño (~3.500 caracteres), así que las diferencias entre
  configuraciones no se pueden generalizar.

## Resultados

_Pendiente de la primera ejecución._
