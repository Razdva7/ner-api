"""Тесты API и веб-интерфейса на настоящих моделях."""
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from main import app

client = TestClient(app)


def post(text, **extra):
    r = client.post("/extract", json={"text": text, **extra})
    assert r.status_code == 200
    return r.json()


def test_home_and_health():
    assert client.get("/").json() == {"status": "ok"}
    assert client.get("/health").json() == {"status": "healthy"}


def test_person_detected():
    types = {e["type"] for e in post("Elon Musk founded SpaceX.")["entities"]}
    assert {"PER", "ORG"} <= types


def test_rare_name_is_whole():
    assert [e["word"] for e in post("Kostya lives in Kazan")["entities"]] == ["Kostya", "Kazan"]


def test_no_entities_and_empty_text():
    assert post("The weather is nice today.")["entities"] == []
    assert post("")["entities"] == []


def test_bad_request():
    assert client.post("/extract", json={}).status_code == 422
    assert client.post("/extract", json={"text": "Привет", "lang": "de"}).status_code == 422


def test_long_text_is_not_cut():
    words = [e["word"] for e in post("Иван живёт в Казани" + "," * 600 + " Мария живёт в Москве", lang="ru")["entities"]]
    assert "Иван" in words and "Мария" in words


def test_russian_analytics():
    data = post("Иван летит в Санкт-Петербург", lang="ru")
    assert data["analytics"][0]["summary"][0] == "Иван за последний год был в Санкт-Петербурге 3 раза."


def test_web_app():
    page = AppTest.from_file("streamlit_app.py", default_timeout=300).run()
    page.button[0].click().run()
    assert not page.exception
    assert page.success[0].value == "Иван за последний год был в Санкт-Петербурге 3 раза."
