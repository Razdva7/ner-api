import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="NER API", layout="centered")
st.title("NER API")
st.caption("Распознавание именованных сущностей (английский / русский)")

model_choice = st.selectbox(
    "Выберите модель / язык",
    ["Английский (distilbert-NER)", "Русский (bert-base-NER-Russian)"]
)

@st.cache_resource
def get_ner_en():
    return pipeline("ner", model="dslim/distilbert-NER", aggregation_strategy="first")

@st.cache_resource
def get_ner_ru():
    return pipeline("ner", model="Gherman/bert-base-NER-Russian", aggregation_strategy="first")

if model_choice == "Английский (distilbert-NER)":
    ner = get_ner_en()
    default_text = "Elon Musk founded SpaceX in California."
else:
    ner = get_ner_ru()
    default_text = "Меня зовут Сергей Иванович, я из Москвы."

text = st.text_area("Введите текст", default_text)

if st.button("Извлечь сущности"):
    if text.strip():
        with st.spinner("Извлечение..."):
            entities = ner(text)

        merged = []
        for e in entities:
            w = e["word"]
            if w.startswith("##") and merged and merged[-1]["type"] == e["entity_group"]:
                merged[-1]["word"] += w[2:]
                merged[-1]["score"] = round(min(merged[-1]["score"], float(e["score"])), 3)
            else:
                merged.append({
                    "word": w.replace("##", ""),
                    "type": e["entity_group"],
                    "score": round(float(e["score"]), 3),
                })

        if merged:
            st.json(merged)
        else:
            st.info("Сущности не найдены")
    else:
        st.warning("Введите текст")
