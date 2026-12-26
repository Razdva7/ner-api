"""Аналитика поездок: имя из текста -> справочник -> готовый ответ. Без ИИ, только CSV."""
import csv
import re
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

DATA = Path(__file__).parent / "data"
NAME_TYPES = {"FIRST_NAME", "PER"}
CITY_TYPES = {"CITY", "LOC"}


def _norm(word):
    return word.lower().replace("ё", "е").strip()


def _read(name):
    with open(DATA / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# форма слова -> (вид, каноническое имя); фраза: «был»/«была» или «в Казани»
FORMS, PHRASE = {}, {}
for row in _read("dictionary.csv"):
    PHRASE[row["name"]] = row["phrase"]
    for form in [row["name"], *row["forms"].split("|")]:
        FORMS[_norm(form)] = (row["kind"], row["name"])

VISITS = [(r["name"], r["city"], date.fromisoformat(r["date"])) for r in _read("visits.csv")]
PEOPLE = [r["name"] for r in _read("dictionary.csv") if r["kind"] == "person"]

# «Последний год» считается от последней записи справочника, а не от сегодняшнего дня:
# тестовые данные статичны и иначе со временем «устарели» бы.
AS_OF = max(d for _, _, d in VISITS)
SINCE = AS_OF - timedelta(days=365)


def _lookup(word, kind):
    """Ищет в справочнике всю сущность, затем её отдельные слова."""
    for part in [word, *word.split()]:
        found = FORMS.get(_norm(part))
        if found and found[0] == kind:
            return found[1]
    return None


def _times(n):
    return f"{n} раза" if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else f"{n} раз"


def _sentence(text, pos):
    return len(re.findall(r"[.!?\n]", text[:pos]))


def analyze(entities, text):
    """Аналитика по каждому человеку из справочника, упомянутому в тексте."""
    people, cities, unknown = {}, [], []
    for e in entities:
        # Город ищем среди всех сущностей: модель иногда принимает «Питер» за имя.
        city = _lookup(e["word"], "city")
        person = _lookup(e["word"], "person") if e["type"] in NAME_TYPES else None
        where = _sentence(text, e["start"])
        if city:
            cities.append((where, city))
        elif person:
            people.setdefault(person, set()).add(where)
        elif e["type"] in CITY_TYPES:
            unknown.append((where, e["word"]))

    def near(items, places):
        # Если людей несколько, город относим к тому, кто назван в том же предложении.
        return list(dict.fromkeys(x for w, x in items if len(people) == 1 or w in places))

    report = []
    for name, places in people.items():
        trips = [(d, c) for n, c, d in VISITS if n == name and SINCE < d <= AS_OF]
        trips.sort(reverse=True)
        count = Counter(c for _, c in trips)
        was = PHRASE[name]
        lines = [
            f"{name} за последний год {was} {PHRASE[c]} {_times(count[c])}."
            if count[c] else f"{name} за последний год не {was} {PHRASE[c]}."
            for c in near(cities, places)
        ]
        lines += [f"Место «{c}» в справочнике не найдено." for c in near(unknown, places)]
        total = ", ".join(f"{c} — {n}" for c, n in count.most_common())
        lines.append(f"Всего поездок за год: {len(trips)} ({total}).")
        report.append({
            "name": name,
            "summary": lines,
            "visits": [{"date": d.isoformat(), "city": c} for d, c in trips],
        })
    return report
