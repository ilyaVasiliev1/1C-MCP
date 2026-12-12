"""Deterministic code-aware RU/EN lexical projection and safe FTS queries."""

from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
import hashlib
import re
import threading
import unicodedata

import snowballstemmer

from .search_common import WORD, STOPWORDS

VERSION = 1
_LOCAL = threading.local()
ACRONYM = re.compile(r"([A-ZА-ЯЁ]+)([A-ZА-ЯЁ][a-zа-яё])")
CAMEL = re.compile(r"([a-zа-яё0-9])([A-ZА-ЯЁ])")
RUSSIAN = re.compile(r"^[а-яё]+$")
ENGLISH = re.compile(r"^[a-z]+$")


def expand(text):
    text = unicodedata.normalize("NFC", text)

    def words(match):
        word = match[0]
        separated = CAMEL.sub(r"\1 \2", ACRONYM.sub(r"\1 \2", word)).replace("_", " ")
        return word if separated == word else word + " " + separated

    return WORD.sub(words, text)


@lru_cache(maxsize=131072)
def stem(word):
    word = word.casefold().replace("ё", "е")
    if len(word) < 3 or len(word) > 64:
        return word
    language = (
        "russian"
        if RUSSIAN.fullmatch(word)
        else "english"
        if ENGLISH.fullmatch(word)
        else None
    )
    if not language:
        return word
    if not hasattr(_LOCAL, "stemmers"):
        _LOCAL.stemmers = {}
    if language not in _LOCAL.stemmers:
        _LOCAL.stemmers[language] = snowballstemmer.stemmer(language)
    return _LOCAL.stemmers[language].stemWord(word)


def terms(text):
    return [w.casefold() for w in WORD.findall(expand(text))]


def projection(title, context, embedding_input):
    body = embedding_input.split("\n\n", 1)[-1]
    title, context, body = map(expand, (title, context, body))
    stems = " ".join(stem(w) for w in WORD.findall(title + " " + context + " " + body))
    return title, context, body, stems


def query_expression(text, with_stems=True):
    tokens = list(dict.fromkeys(w for w in terms(text) if w not in STOPWORDS))[:32]

    def quote(word):
        return '"' + word.replace('"', '""') + '"'

    clauses = []
    for word in tokens:
        raw = "{title context body} : " + quote(word)
        clauses.append(
            "(" + raw + " OR stems : " + quote(stem(word)) + ")" if with_stems else raw
        )
    return " OR ".join(clauses)


def profile():
    return dict(
        version=VERSION,
        identifier_rules_sha256=hashlib.sha256(
            Path(__file__).with_name("metadata_names.py").read_bytes()
        ).hexdigest(),
        stemmer_package=version("snowballstemmer"),
        tokenizer="unicode61",
        languages=["russian", "english"],
        identifier_expansion="camel-acronym-underscore",
    )
