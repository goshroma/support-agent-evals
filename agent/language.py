import re
from typing import Literal

Script = Literal["devanagari", "latin"]

DEVANAGARI_LETTER = re.compile(r"[\u0900-\u097F]")
LATIN_LETTER = re.compile(r"[A-Za-z]")
DEVANAGARI_SHARE = 0.3

REPAIR_NOTES: dict[Script, str] = {
    "latin": (
        "Your previous answer used Devanagari script, but the customer wrote in Latin script. "
        "Write the reply only in Latin script, in English unless the customer wrote Hinglish. Do not use Devanagari."
    ),
    "devanagari": (
        "Your previous answer was not in Hindi, but the customer wrote in Hindi. "
        "Write the reply in Hindi using Devanagari script."
    ),
}

FALLBACK_QUESTIONS: dict[Script, str] = {
    "latin": "Could you share what is failing, since when, and an order or payment ID?",
    "devanagari": "कृपया बताएं कि क्या काम नहीं कर रहा है, कब से, और ऑर्डर या पेमेंट ID क्या है?",
}


def script_of(text: str) -> Script:
    deva = len(DEVANAGARI_LETTER.findall(text))
    latin = len(LATIN_LETTER.findall(text))
    if deva and deva >= DEVANAGARI_SHARE * (deva + latin):
        return "devanagari"
    return "latin"


def ticket_script(context: dict) -> Script:
    ticket = context["ticket"]
    return script_of(f"{ticket.get('subject', '')} {ticket.get('description', '')}")


def reply_matches(reply: str, expected: Script) -> bool:
    if expected == "latin":
        return not DEVANAGARI_LETTER.search(reply)
    return script_of(reply) == "devanagari"
