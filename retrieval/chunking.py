import re
from dataclasses import dataclass

SENTENCE_END = re.compile(r"(?<=[.!?।])\s+")


@dataclass(frozen=True)
class Chunk:
    article_id: int
    chunk_index: int
    title: str
    text: str

    @property
    def indexed_text(self) -> str:
        return f"{self.title}\n{self.text}"


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_END.split(text.strip()) if s.strip()]


def chunk_article(article: dict, max_words: int | None = 80, overlap_sentences: int = 1) -> list[Chunk]:
    body = article.get("body") or ""
    title = article.get("title") or ""
    if max_words is None:
        return [Chunk(article["id"], 0, title, body)]
    sentences = split_sentences(body) or [""]
    chunks: list[Chunk] = []
    current: list[str] = []
    for sentence in sentences:
        words = sum(len(s.split()) for s in current) + len(sentence.split())
        if current and words > max_words:
            chunks.append(Chunk(article["id"], len(chunks), title, " ".join(current)))
            current = current[-overlap_sentences:] if overlap_sentences else []
        current.append(sentence)
    chunks.append(Chunk(article["id"], len(chunks), title, " ".join(current)))
    return chunks


def chunk_articles(articles: list[dict], max_words: int | None = 80, overlap_sentences: int = 1) -> list[Chunk]:
    return [c for a in articles for c in chunk_article(a, max_words, overlap_sentences)]
