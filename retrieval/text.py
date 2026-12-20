import unicodedata

STOPWORDS = frozenset(
    """a an and are as at be but by can do does for from has have how i if in into is it its
    me my no not of on or our so than that the their them then there these they this to was we
    were what when where which who why will with you your""".split()
)


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text).lower()


def stem(token: str) -> str:
    if token.isascii() and len(token) > 4:
        for suffix in ("ing", "ed"):
            if token.endswith(suffix) and len(token) - len(suffix) >= 4:
                return token[: -len(suffix)]
        if token.endswith("s") and not token.endswith("ss"):
            return token[:-1]
    return token


def _is_word_char(char: str) -> bool:
    return unicodedata.category(char)[0] in "LNM"


def words(text: str) -> list[str]:
    tokens, current = [], []
    for char in normalize(text):
        if _is_word_char(char):
            current.append(char)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return tokens


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in words(text) if t not in STOPWORDS]
