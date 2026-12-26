from datetime import date

import streamlit as st

from analytics import AS_OF, PEOPLE, analyze
from ner import extract, load_model
from speech import load_recognizer, transcribe

EXAMPLES = {
    "ru": "Иван летит в Санкт-Петербург",
    "en": "Elon Musk founded SpaceX in California.",
}
LABELS = {"ru": "Русский (bert-base-NER-Russian)", "en": "Английский (distilbert-NER)"}

st.set_page_config(page_title="NER: имена и поездки", layout="centered")
st.title("Имена и поездки")
st.caption("ИИ находит в тексте или речи имена и места, а справочник подсказывает, куда человек ездил")

get_ner = st.cache_resource(load_model, show_spinner="Загружаю языковую модель...")
get_recognizer = st.cache_resource(load_recognizer, show_spinner="Загружаю модель распознавания речи...")

st.info(
    f"**Аналитика поездок есть по {len(PEOPLE)} вымышленным людям: {', '.join(PEOPLE)}.** "
    "Упомяните любого из них, и приложение покажет его поездки за последний год. "
    "Для остальных имён текст просто разбирается на сущности."
)

lang = st.selectbox("Язык / модель", list(LABELS), format_func=LABELS.get)
key = f"text_{lang}"
st.session_state.setdefault(key, EXAMPLES[lang])
run = False

if lang == "ru":
    audio = st.audio_input("Надиктуйте фразу (до 25 секунд)")
    # Каждую запись распознаём один раз, чтобы не затирать правки пользователя.
    if audio and audio.file_id != st.session_state.get("audio_id"):
        st.session_state["audio_id"] = audio.file_id
        try:
            spoken = transcribe(get_recognizer(), audio)
        except ValueError as error:
            st.warning(str(error))
        else:
            if spoken:
                st.session_state[key] = spoken
                run = True
            else:
                st.warning("Речь не распознана, попробуйте ещё раз.")

text = st.text_area("Или введите текст", key=key)
run = st.button("Извлечь сущности", type="primary") or run

if run and not text.strip():
    st.warning("Введите текст")
elif run:
    with st.spinner("Извлечение..."):
        entities = extract(get_ner(lang), text)

    for person in analyze(entities, text):
        st.subheader(f"Поездки: {person['name']}")
        *answers, total = person["summary"]
        for line in answers:
            st.success(line)
        st.write(total)
        st.dataframe(
            [{"Дата": f"{date.fromisoformat(v['date']):%d.%m.%Y}", "Город": v["city"]} for v in person["visits"]],
            hide_index=True,
        )
        st.caption(f"Тестовые данные, период: год до {AS_OF:%d.%m.%Y}")

    st.subheader("Найденные сущности")
    if entities:
        st.dataframe(
            [{"Фрагмент": e["word"], "Тип": e["type"], "Уверенность": e["score"]} for e in entities],
            hide_index=True,
        )
    else:
        st.info("Сущности не найдены")
