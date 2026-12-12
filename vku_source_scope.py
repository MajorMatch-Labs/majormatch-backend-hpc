"""Match an explicitly named undergraduate degree variant in VKU sources."""

import re
import unicodedata


def degree_tracks(text: str) -> set[str]:
    folded = "".join(
        char for char in unicodedata.normalize("NFD", text.casefold())
        if not unicodedata.combining(char)
    )
    if re.search(r"(?<!\w)(?:tu\s+)?(?:cu nhan|ky su)\s+(?:sang|len)\b", folded):
        return {"bachelor", "engineer"}
    return {
        track for phrase, track in (("cu nhan", "bachelor"), ("ky su", "engineer"))
        if re.search(rf"(?<!\w){phrase}(?!\w)", folded)
    }
