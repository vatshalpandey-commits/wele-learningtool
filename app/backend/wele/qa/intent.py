"""Intent parsing (M7, WF-04 section 3): multilingual rules first, an LLM only for times written as words.

Intents and the retrieval plan each one picks (WF-04 section 4):

* ``point``: a time ``t`` ("at 15:00", "15 मिनट पर", "15வது நிமிடத்தில்", "15-ാം മിനിറ്റിൽ", "1:02:10");
* ``visual``: the visual flag plus a time (an explicit one, "this slide", or the playback time);
* ``range``: ``t1``-``t2`` ("between 12:00 and 13:00", "12–13 min", "12:00 से 13:00 तक", relative forms such as
  "first 5 minutes", "beginning", "end");
* ``summary``: summarize, overview, key points, सारांश, சுருக்கம், സംഗ്രഹം;
* ``general``: anything else about one video ("compare", "difference" and "versus" get a larger top-k);
* ``library``: any question asked of the whole library.

Two-part times are MM:SS and three-part times H:MM:SS; "15 min 30 s" works too. A time unit with no digits
("fifteen minutes", "पंद्रह मिनट") needs the LLM (:func:`apply_llm_times`). A time past the video's end is a
clarification ("This video is 42:10 long") and no retrieval runs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import regex as re

RELATIVE_SPAN_S = 300.0  # "beginning" and "end" cover five minutes
TIME_TOLERANCE_S = 0.5

# Time units ---------------------------------------------------------------------------------------------------
_H_WORDS = r"hours?|hrs?|घंटे|घंटा|घण्टे|மணி\w*|മണിക്കൂ\w*"
_H = rf"(?:{_H_WORDS}|h)"
_M_WORDS = r"minutes?|mins?|मिनट|मिनिट|நிமிட\w*|நிமிஷ\w*|മിനിറ്റ\w*|മിനിട്ട\w*"
_M = rf"(?:{_M_WORDS}|m)"
_S_WORDS = r"seconds?|secs?|सेकंड|सेकेंड|வினாடி\w*|விநாடி\w*|நொடி\w*|സെക്കൻഡ\w*|സെക്കന്റ\w*"
_S = rf"(?:{_S_WORDS}|s)"
_ORD = r"(?:\s*-?\s*(?:वें|वां|वाँ|वीं|வது|ஆவது|ാം|ആം|-ാം|st|nd|rd|th))?"  # 15वें, 15வது, 15-ാം, 15th
_END = r"(?![\p{L}\p{N}])"
UNIT_WORD = re.compile(rf"(?<![\p{{L}}])(?:{_M_WORDS}|{_S_WORDS}|{_H_WORDS}){_END}", re.IGNORECASE)  # words only, not "m"

_HMS = re.compile(r"(?<![\d:])(\d{1,2}):([0-5]\d):([0-5]\d)(?![\d:])")
_MS = re.compile(r"(?<![\d:])(\d{1,3}):([0-5]\d)(?![\d:])")
_COMPOUND = re.compile(  # 1 h 2 min 10 s, 15 min 30 s, 90 seconds, 15 मिनट, 15வது நிமிடத்தில், 15-ാം മിനിറ്റിൽ
    rf"(?<![\d.:])(?:(\d+){_ORD}\s*{_H}{_END})?\s*(?:(?:and\s+)?(\d+(?:\.\d+)?){_ORD}\s*{_M}{_END})?\s*"
    rf"(?:(?:and\s+)?(\d+){_ORD}\s*{_S}{_END})?", re.IGNORECASE)
_MINUTE_N = re.compile(r"\b(?:minute|min)\s+(\d+(?:\.\d+)?)\b", re.IGNORECASE)  # "minute 15"
_SPAN_UNITS = re.compile(rf"(?<![\d.:])(\d+(?:\.\d+)?)\s*(?:[-–—]|to|and|से|முதல்|മുതൽ)\s*(\d+(?:\.\d+)?){_ORD}\s*({_M}|{_S}){_END}",
                         re.IGNORECASE)  # 12–13 min, 12 to 13 minutes

_RANGE_CONNECTOR = re.compile(r"[-–—]|\b(?:to|and|till|until|through|thru|between|from)\b|से|तक|और|முதல்|வரை|மற்றும்|മുതൽ|വരെ|ഉം",
                              re.IGNORECASE)

# Relative times ----------------------------------------------------------------------------------------------
_FIRST_N = re.compile(rf"(?:\b(?:first|initial|opening)|पहले|शुरुआती|முதல்|ആദ്യ(?:ത്തെ)?)\s+(\d+(?:\.\d+)?)\s*({_M}|{_S}){_END}",
                      re.IGNORECASE)
_LAST_N = re.compile(rf"(?:\b(?:last|final|closing)|आखिरी|आख़िरी|अंतिम|கடைசி|இறுதி|അവസാന(?:ത്തെ)?)\s+(\d+(?:\.\d+)?)\s*({_M}|{_S}){_END}",
                     re.IGNORECASE)
_BEGINNING = re.compile(r"\b(?:beginning|the start|at the start|start of the video|opening|intro(?:duction)?)\b|शुरुआत|शुरू में|"
                        r"தொடக்க\w*|ஆரம்ப\w*|തുടക്ക\w*|ആരംഭ\w*", re.IGNORECASE)
_ENDING = re.compile(r"\b(?:the end|at the end|ending|end of the video|conclusion|closing)\b|अंत(?!र)|आखिर में|"
                     r"முடிவ\w*|இறுதி\w*|അവസാന\w*", re.IGNORECASE)
_NOW = re.compile(r"\b(?:now|right now|here|currently|this (?:slide|point|part|moment|screen|frame|diagram|chart|graph|code))\b|"
                  r"अभी|यहाँ|यहां|इस (?:स्लाइड|समय|हिस्से)|இப்போது|இங்கே|இந்த (?:ஸ்லைடு|இடத்தில்)|ഇപ്പോൾ|ഇവിടെ|ഈ (?:സ്ലൈഡ്|ഭാഗം)",
                  re.IGNORECASE)

# Kinds -------------------------------------------------------------------------------------------------------
_VISUAL = re.compile(r"\b(?:slides?|diagrams?|charts?|graphs?|figures?|tables?|code|screens?|images?|plots?|pictures?|on screen|"
                     r"shown|equation)\b|स्लाइड|आरेख|ग्राफ़|ग्राफ|चित्र|कोड|तालिका|स्क्रीन|ஸ்லைடு|ஸ்லைட்|வரைபட\w*|படம்|குறியீடு|"
                     r"அட்டவணை|திரை|സ്ലൈഡ്|ഡയഗ്രം|ഗ്രാഫ്|ചിത്രം|കോഡ്|പട്ടിക|സ്ക്രീൻ", re.IGNORECASE)
_VISUAL_KIND = (
    ("diagram", re.compile(r"\bdiagrams?\b|\bfigures?\b|आरेख|ஆரேக\w*|ഡയഗ്രം|வரைபட\w*", re.IGNORECASE)),
    ("chart", re.compile(r"\b(?:charts?|graphs?|plots?)\b|ग्राफ़|ग्राफ|வரைபடம்|ഗ്രാഫ്|ചാർട്ട്", re.IGNORECASE)),
    ("code", re.compile(r"\bcode\b|कोड|குறியீடு|கோட்|കോഡ്", re.IGNORECASE)),
)
_SUMMARY = re.compile(r"\b(?:summari[sz]e|summary|overview|key points|main points|recap|gist|tl;?dr)\b|सारांश|"
                      r"சுருக்க\w*|முக்கிய குறிப்பு\w*|സംഗ്രഹ\w*|ചുരുക്ക\w*", re.IGNORECASE)
_COMPARE = re.compile(r"\b(?:compare|comparison|difference|differences|differ|versus|vs\.?)\b|तुलना|अंतर|फर्क|"
                      r"ஒப்பிடு\w*|ஒப்பீடு|வேறுபாடு\w*|താരതമ്യ\w*|വ്യത്യാസ\w*", re.IGNORECASE)

# A visual question about the whole video is not anchored at the playback time.
_WHOLE_VIDEO = re.compile(r"\b(?:video|lecture|course|whole|all|every|any|anywhere|which|where)\b|वीडियो|पूरे|सभी|வீடியோ|"
                          r"எல்லா|எந்த|വീഡിയോ|എല്ലാ|ഏത്", re.IGNORECASE)

COMPARISON_TOP_K = 20


@dataclass
class Intent:
    kind: str  # point | visual | range | summary | general | library
    t: float | None = None
    t1: float | None = None
    t2: float | None = None
    visual: bool = False
    visual_kind: str | None = None
    comparison: bool = False
    relative: str | None = None  # first_n | last_n | beginning | end | now
    source: str = "rules"  # rules | llm
    needs_llm: bool = False  # a time unit without digits: the LLM extracts the time
    clarification: str | None = None  # set when the time is out of range: no retrieval runs
    details: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        out = {k: v for k, v in asdict(self).items() if k not in ("needs_llm", "details")}
        return {k: v for k, v in out.items() if (v is not None and v is not False) or k in ("kind", "visual")}


def hms(seconds: float) -> str:
    total = int(max(0.0, seconds))
    h, rest = divmod(total, 3600)
    return f"{h}:{rest // 60:02d}:{rest % 60:02d}" if h else f"{rest // 60}:{rest % 60:02d}"


@dataclass(frozen=True)
class _Time:
    start: int
    end: int
    seconds: float


def _times(text: str) -> list[_Time]:
    """Every absolute time in ``text``, in order, without overlaps."""
    found: list[_Time] = []
    taken: list[tuple[int, int]] = []

    def free(a: int, b: int) -> bool:
        return all(b <= x or a >= y for x, y in taken)

    def add(a: int, b: int, seconds: float) -> None:
        if free(a, b):
            found.append(_Time(a, b, seconds))
            taken.append((a, b))

    for m in _HMS.finditer(text):
        add(m.start(), m.end(), int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]))
    for m in _MS.finditer(text):
        add(m.start(), m.end(), int(m[1]) * 60 + int(m[2]))
    for m in _SPAN_UNITS.finditer(text):  # "12–13 min": both numbers take the unit
        scale = 1.0 if re.fullmatch(_S, m[3], re.IGNORECASE) else 60.0
        if free(m.start(), m.end()):
            mid = m.start(2)
            add(m.start(1), m.end(1), float(m[1]) * scale)
            add(mid, m.end(), float(m[2]) * scale)
    for m in _COMPOUND.finditer(text):
        if not m.group(0).strip() or not (m[1] or m[2] or m[3]):
            continue
        seconds = (int(m[1]) * 3600 if m[1] else 0) + (float(m[2]) * 60 if m[2] else 0) + (int(m[3]) if m[3] else 0)
        a = m.start() + len(m.group(0)) - len(m.group(0).lstrip())
        add(a, m.end(), seconds)
    for m in _MINUTE_N.finditer(text):
        add(m.start(), m.end(), float(m[1]) * 60)
    return sorted(found, key=lambda t: t.start)


def _visual_kind(text: str) -> str | None:
    for kind, pattern in _VISUAL_KIND:
        if pattern.search(text):
            return kind
    return None


def parse(text: str, *, scope: str = "video", duration_s: float | None = None, playback_time_s: float | None = None) -> Intent:
    """The intent of a question (``text`` with ASCII digits). ``duration_s`` checks the range; ``playback_time_s``
    resolves "now", "here" and "this slide", and anchors a visual question that names no time."""
    visual = bool(_VISUAL.search(text))
    kind_of_visual = _visual_kind(text) if visual else None
    comparison = bool(_COMPARE.search(text))
    if scope == "library":
        return Intent("library", visual=visual, visual_kind=kind_of_visual, comparison=comparison)

    intent = Intent("general", visual=visual, visual_kind=kind_of_visual, comparison=comparison)
    rest = text
    m_first, m_last = _FIRST_N.search(text), _LAST_N.search(text)
    times = _times(text)
    if len(times) >= 2 and _RANGE_CONNECTOR.search(text[times[0].end:times[1].start] + " " + text[:times[0].start]):
        a, b = sorted((times[0].seconds, times[1].seconds))
        intent.kind, intent.t1, intent.t2 = "range", a, b
    elif m_first:
        scale = 1.0 if re.fullmatch(_S, m_first[2], re.IGNORECASE) else 60.0
        intent.kind, intent.t1, intent.t2, intent.relative = "range", 0.0, float(m_first[1]) * scale, "first_n"
    elif m_last and duration_s is not None:
        scale = 1.0 if re.fullmatch(_S, m_last[2], re.IGNORECASE) else 60.0
        intent.kind, intent.relative = "range", "last_n"
        intent.t1, intent.t2 = max(0.0, duration_s - float(m_last[1]) * scale), duration_s
    elif times:
        intent.kind, intent.t = "point", times[0].seconds
    elif _NOW.search(rest) and playback_time_s is not None:
        intent.kind, intent.t, intent.relative = "point", float(playback_time_s), "now"
    elif _BEGINNING.search(rest) and not _SUMMARY.search(rest):
        end = RELATIVE_SPAN_S if duration_s is None else min(duration_s, RELATIVE_SPAN_S)
        intent.kind, intent.t1, intent.t2, intent.relative = "range", 0.0, end, "beginning"
    elif _ENDING.search(rest) and duration_s is not None and not _SUMMARY.search(rest):
        intent.kind, intent.t1, intent.t2, intent.relative = "range", max(0.0, duration_s - RELATIVE_SPAN_S), duration_s, "end"
    elif UNIT_WORD.search(text) and not re.search(r"\d", text):
        intent.needs_llm = True  # "fifteen minutes", "पंद्रह मिनट": the LLM reads the number words
    elif _SUMMARY.search(text):
        intent.kind = "summary"

    if intent.kind == "point" and visual:
        intent.kind = "visual"
    elif (intent.kind == "general" and visual and playback_time_s is not None and not comparison and not intent.needs_llm
          and not _WHOLE_VIDEO.search(text)):
        intent.kind, intent.t, intent.relative = "visual", float(playback_time_s), "now"  # "what does this diagram show?"
    return check_range(intent, duration_s)


def check_range(intent: Intent, duration_s: float | None) -> Intent:
    """Out of range: a clarification and no retrieval. A range that runs past the end is cut at the end."""
    if duration_s is None:
        return intent
    limit = duration_s + TIME_TOLERANCE_S
    late = (intent.t is not None and intent.t > limit) or (intent.t1 is not None and intent.t1 >= limit)
    if late:
        asked = intent.t if intent.t is not None else intent.t1
        intent.clarification = f"This video is {hms(duration_s)} long, so there is nothing at {hms(asked or 0)}. " \
                               f"Ask about a time up to {hms(duration_s)}."
        intent.details = {"reason": "time_out_of_range", "duration_s": duration_s, "asked_s": asked}
    elif intent.t2 is not None and intent.t2 > duration_s:
        intent.t2 = duration_s
    return intent


# The LLM fallback for times written as words ------------------------------------------------------------------

TIME_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["t", "t1", "t2"],
    "additionalProperties": False,
    "properties": {
        "t": {"type": ["number", "null"], "minimum": 0},
        "t1": {"type": ["number", "null"], "minimum": 0},
        "t2": {"type": ["number", "null"], "minimum": 0},
    },
}

TIME_INSTRUCTIONS = """Extract the time a question about a video refers to. Answer with JSON only.
- t: one point in time, in seconds from the start of the video, or null.
- t1, t2: the start and end of a time range, in seconds, or null.
Numbers may be written as words in English, Hindi, Tamil or Malayalam ("fifteen minutes" = 900, "पंद्रह मिनट" = 900).
If the question names no time, all three are null."""


def apply_llm_times(intent: Intent, result: dict[str, Any] | None, *, duration_s: float | None) -> Intent:
    """Fill the intent from the LLM's ``{"t", "t1", "t2"}``. Nothing usable -> the intent stays general/visual."""
    intent.needs_llm = False
    if not result:
        return intent
    t, t1, t2 = (result.get(k) for k in ("t", "t1", "t2"))
    if isinstance(t1, (int, float)) and isinstance(t2, (int, float)) and t2 > t1:
        intent.kind, intent.t1, intent.t2, intent.source = "range", float(t1), float(t2), "llm"
    elif isinstance(t, (int, float)):
        intent.kind, intent.t, intent.source = ("visual" if intent.visual else "point"), float(t), "llm"
    return check_range(intent, duration_s)
