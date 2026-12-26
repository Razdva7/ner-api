"""Тесты API и веб-интерфейса на настоящей модели."""
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from main import app

client = TestClient(app)


def post(text):
    r = client.post("/extract", json={"text": text})
    assert r.status_code == 200
    return r.json()


def test_home_and_health():
    assert client.get("/").json() == {"status": "ok"}
    assert client.get("/health").json() == {"status": "healthy"}


def test_name_and_city_detected():
    found = [(e["word"], e["type"]) for e in post("Меня зовут Сергей Иванович, я из Москвы.")["entities"]]
    assert found == [("Сергей", "FIRST_NAME"), ("Иванович", "MIDDLE_NAME"), ("Москвы", "CITY")]


def test_empty_text():
    assert post("") == {"text": "", "entities": [], "analytics": []}


def test_bad_request():
    assert client.post("/extract", json={}).status_code == 422


def test_long_text_is_not_cut():
    words = [e["word"] for e in post("Иван живёт в Казани" + "," * 600 + " Мария живёт в Москве")["entities"]]
    assert "Иван" in words and "Мария" in words


def test_analytics():
    data = post("Иван летит в Санкт-Петербург")
    assert data["analytics"][0]["summary"][0] == "Иван за последний год был в Санкт-Петербурге 3 раза."


def test_web_app():
    page = AppTest.from_file("streamlit_app.py", default_timeout=300).run()
    page.button[0].click().run()
    assert not page.exception
    assert page.success[0].value == "Иван за последний год был в Санкт-Петербурге 3 раза."
