"""One shared spaCy pipeline for the whole process (each spacy.load costs ~22 MiB more)."""
from functools import lru_cache


@lru_cache(maxsize=1)
def get_nlp():
    import spacy
    return spacy.load("en_core_web_sm")
