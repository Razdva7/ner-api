from functools import lru_cache
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

from analytics import analyze
from ner import extract, load_model

app = FastAPI(title="NER API")

# Модель загружается при первом запросе и остаётся в памяти.
get_ner = lru_cache(load_model)


class Item(BaseModel):
    text: str
    lang: Literal["ru", "en"] = "en"


@app.get("/")
def home():
    return {"status": "ok"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/extract")
def extract_entities(item: Item):
    entities = extract(get_ner(item.lang), item.text)
    return {"text": item.text, "entities": entities, "analytics": analyze(entities, item.text)}
