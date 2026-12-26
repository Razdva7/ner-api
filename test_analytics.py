"""Быстрые тесты без загрузки моделей: справочник, подсчёт, чтение WAV."""
import io
import wave

from analytics import analyze
from ner import extract
from speech import read_wav


def ent(text, *found):
    """Собирает сущности так, как их вернула бы модель."""
    return [{"word": w, "type": t, "start": text.index(w), "end": text.index(w) + len(w), "score": 0.9}
            for w, t in found]


def first_line(text, *found):
    return analyze(ent(text, *found), text)[0]["summary"][0]


def test_ivan_was_in_petersburg_three_times():
    # Поездка от 14.06.2025 старше года и не считается.
    answer = first_line("Иван летит в Санкт-Петербург", ("Иван", "FIRST_NAME"), ("Санкт-Петербург", "CITY"))
    assert answer == "Иван за последний год был в Санкт-Петербурге 3 раза."


def test_forms_and_city_tagged_as_name():
    # «Питера» модель помечает как имя, справочник всё равно находит город.
    answer = first_line("Алина вернулась из Питера", ("Алина", "FIRST_NAME"), ("Питера", "FIRST_NAME"))
    assert answer == "Алина за последний год была в Санкт-Петербурге 2 раза."


def test_no_trips_and_unknown_city():
    assert first_line("Иван едет в Уфу", ("Иван", "FIRST_NAME"), ("Уфу", "CITY")) == "Иван за последний год не был в Уфе."
    assert "не найдено" in first_line("Иван едет в Тверь", ("Иван", "FIRST_NAME"), ("Тверь", "CITY"))


def test_unknown_person_has_no_analytics():
    text = "Анна летит в Казань. Александра тоже."
    assert analyze(ent(text, ("Анна", "FIRST_NAME"), ("Казань", "CITY"), ("Александра", "FIRST_NAME")), text) == []


def test_cities_are_not_mixed_between_people():
    text = "Мария летит в Казань. Фарид едет в Уфу."
    maria, farid = analyze(ent(text, ("Мария", "FIRST_NAME"), ("Казань", "CITY"), ("Фарид", "FIRST_NAME"), ("Уфу", "CITY")), text)
    assert maria["summary"][0] == "Мария за последний год была в Казани 2 раза."
    assert farid["summary"][0] == "Фарид за последний год был в Уфе 4 раза."
    assert len(maria["summary"]) == len(farid["summary"]) == 2


def test_split_city_is_merged():
    # Реальный ответ русской модели: «Санкт», «-», «петербург» тремя сущностями.
    raw = [("Иван", "FIRST_NAME", 0, 4), ("Санкт", "CITY", 13, 18), ("-", "CITY", 18, 19), ("петербург", "CITY", 19, 28)]
    model = lambda _: [{"word": w, "entity_group": t, "start": s, "end": e, "score": 0.9} for w, t, s, e in raw]
    assert [e["word"] for e in extract(model, "Иван летит в Санкт-петербург")] == ["Иван", "Санкт-петербург"]


def test_read_wav():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x40" * 16000)
    buffer.seek(0)
    samples, rate = read_wav(buffer)
    assert rate == 16000 and len(samples) == 16000 and samples[0] == 0.5
