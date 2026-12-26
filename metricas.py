import re
import unicodedata

ABSTENCION = re.compile(
    r"no (tengo|dispongo|cuento|hay|se (menciona|especifica|indica|incluye)|"
    r"encuentro|aparece|figura|proporciona|incluye)|informacion suficiente|"
    r"(don't|do not) have"
)


def normaliza(texto: str) -> str:
    t = unicodedata.normalize("NFKD", texto.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"(?<=\d)[.,](?=\d{3}(?!\d))", "", t)  # 28,500 -> 28500
    return re.sub(r"(?<=\d),(?=\d)", ".", t)          # 6,8 -> 6.8


def contiene(texto: str, valores: list[str]) -> bool:
    t = normaliza(texto)
    return all(
        re.search(rf"(?<![\w.]){re.escape(v)}(?!\d|\.\d)", t) for v in valores
    )


def se_abstiene(respuesta: str) -> bool:
    return bool(ABSTENCION.search(normaliza(respuesta)))


def acierta(tipo: str, respuesta: str, valores: list[str]) -> bool:
    if tipo == "trampa":
        return se_abstiene(respuesta)
    return contiene(respuesta, valores)
