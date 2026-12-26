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

**Métricas:** acierto, recuperación (el dato estaba en el contexto) y
latencia. Cada ejecución queda registrada en MLflow.

## Uso

```bash
git clone https://github.com/ZelDaniela/chatbot-rag-vehiculos
git clone https://github.com/ZelDaniela/rag-lupa && cd rag-lupa
python -m venv .venv && source .venv/bin/activate
pip install -r ../chatbot-rag-vehiculos/requirements.txt -r requirements.txt
# Gratis y en local (instala antes https://ollama.com)
ollama pull llama3.2 && ollama pull bge-m3
python lupa.py
# Con OpenAI: copia .env.example a .env y añade tu clave
python lupa.py --proveedor openai
streamlit run panel.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Limitaciones

- El acierto se mide buscando valores en el texto: es barato y reproducible,
  pero puede dar falsos positivos. Conviene revisar respuestas a mano.
- Sin métrica de fidelidad: un juez `llama3.2` rechazaba incluso abstenciones
  correctas, así que la retiré.
- El corpus es muy pequeño (~3.500 caracteres), así que las diferencias entre
  configuraciones no se pueden generalizar.

## Resultados

<img width="1920" height="722" alt="RAG lupa" src="https://github.com/user-attachments/assets/d6023d79-1245-499c-8155-2f0ef1813684" />

Ollama en local (`llama3.2` + `bge-m3`). No son los modelos de OpenAI del chatbot.

| Config (chunk/overlap/k) | Acierto | Recuperación |
|---|---|---|
| actual (1000/200/4) | 0,773 | 1,000 |
| pequenos_k8 (300/50/8) | 0,773 | 0,938 |
| medianos_k2 (600/100/2) | 0,682 | 0,938 |
| pequenos (300/50/4) | 0,682 | 0,812 |

<img width="1920" height="551" alt="RAG LUP4" src="https://github.com/user-attachments/assets/1fe77214-adb9-46aa-830f-d79fc0b57345" />

Con la configuración actual:

- **Contradicciones: 0 de 4.** Los dos valores estaban en el contexto, pero el
  bot no respondió con ambos ni avisó del conflicto.
- **Alucinación:** afirmó que se ofrece financiación a 60 meses, algo que no
  está en los documentos.
- **Fallos que la métrica no detecta** (revisión manual): dijo no tener datos de
  la Pickup y luego los usó; y generalizó una garantía de 5 años a otros
  modelos, cuando hay de 3 y de 8.

Siguiente paso: pedir en el prompt que avise de las contradicciones y volver a medir.
