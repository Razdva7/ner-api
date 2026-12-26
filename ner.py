"""Работа с NER-моделями. Общий модуль для веб-интерфейса и API."""
from transformers import pipeline

MODELS = {
    "ru": "Gherman/bert-base-NER-Russian",
    "en": "dslim/distilbert-NER",
}

# Составные названия («Нижний Новгород») русская модель отдаёт по словам,
# поэтому соседние фрагменты этих типов склеиваются через пробел.
PLACE_TYPES = {"COUNTRY", "REGION", "CITY", "DISTRICT", "STREET", "HOUSE"}


def load_model(lang):
    # stride: текст длиннее 512 токенов обрабатывается по частям с перекрытием,
    # а не обрезается молча.
    return pipeline("ner", model=MODELS[lang], aggregation_strategy="first", stride=128)


def extract(ner, text):
    """Возвращает список сущностей: word, type, score, start, end."""
    result = []
    for e in ner(text):
        start, end = e["start"], e["end"]
        kind, score = e["entity_group"], float(e["score"])
        prev = result[-1] if result else None
        gap = text[prev["end"]:start] if prev else None
        joined = gap == "" or (gap == " " and kind in PLACE_TYPES)
        if prev and prev["type"] == kind and joined:
            prev["end"] = end
            prev["word"] = text[prev["start"]:end]
            prev["score"] = min(prev["score"], score)
        else:
            result.append({"word": text[start:end], "type": kind, "score": score,
                           "start": start, "end": end})
    for e in result:
        e["score"] = round(e["score"], 3)
    return result
