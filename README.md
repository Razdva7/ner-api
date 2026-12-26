# Имена и поездки (NER API)

![CI](https://github.com/Razdva7/ner-api/actions/workflows/ci.yml/badge.svg)

Приложение находит в тексте или речи имена и места, а затем ищет человека в справочнике и показывает его поездки за последний год.

> «Иван летит в Санкт-Петербург» → **Иван за последний год был в Санкт-Петербурге 3 раза.**

**Приложение:** https://ner-api-v7q3ruoewjxxejadubu2hk.streamlit.app/

Аналитика есть по пяти вымышленным людям: Иван, Мария, Александр, Фарид, Алина. Для остальных имён текст просто разбирается на сущности.

## Модели

| Задача | Модель |
|---|---|
| Речь → текст (русский) | [GigaAM-v3](https://huggingface.co/ai-sage/GigaAM-v3) в формате ONNX |
| Имена и места, русский | [Gherman/bert-base-NER-Russian](https://huggingface.co/Gherman/bert-base-NER-Russian) |
| Имена, места, организации, английский | [dslim/distilbert-NER](https://huggingface.co/dslim/distilbert-NER) |

## Файлы

| Файл | Назначение |
|---|---|
| `streamlit_app.py` | веб-интерфейс |
| `main.py` | REST API (FastAPI) |
| `ner.py` | загрузка NER-моделей и склейка сущностей |
| `speech.py` | распознавание речи |
| `analytics.py` | поиск в справочнике и подсчёт поездок |
| `data/visits.csv` | тестовые поездки |
| `data/dictionary.csv` | формы имён и городов |
| `test_analytics.py`, `test_main.py` | тесты |

## Запуск

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
streamlit run streamlit_app.py      # веб-интерфейс, http://localhost:8501
uvicorn main:app --reload           # API, http://127.0.0.1:8000/docs
pytest -v                           # тесты
```

## Пример запроса к API

```bash
curl -X POST http://localhost:8000/extract \
  -H "Content-Type: application/json" \
  -d '{"text": "Иван летит в Санкт-Петербург", "lang": "ru"}'
```

## Ограничения

- Русская модель не распознаёт организации: в её обучающих данных только имена и места.
- Человек определяется только по имени, без фамилии.
- Формы «Александра» и «Фарида» не считаются Александром и Фаридом, потому что совпадают с женскими именами.
- Одна голосовая запись не длиннее 25 секунд.
