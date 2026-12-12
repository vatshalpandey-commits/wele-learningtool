"""Captions (I20): valid WebVTT and SubRip for every view, cue times that match the segments, long segments
split at word boundaries, at most two lines, and Indian-script text never cut inside a grapheme cluster."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from typing import Any

import pytest
import regex
from fastapi.testclient import TestClient

from wele import captions
from wele.captions import Cue, build_cues, clusters, srt, webvtt
from wele.storage.artifacts import ArtifactStore
from wele.storage.paths import PathResolver

MALAYALAM_LONG = ("ഈ വീഡിയോയിൽ ഗ്രേഡിയന്റ് ഡിസെന്റ് എന്ന ആശയം വളരെ ലളിതമായി വിശദീകരിക്കുന്നു, ക്ഷമയോടെ ശ്രദ്ധിച്ചാൽ "
                  "എല്ലാ ഘട്ടങ്ങളും മനസ്സിലാക്കാം, പ്രത്യേകിച്ച് ലേണിംഗ് റേറ്റ് എങ്ങനെ തിരഞ്ഞെടുക്കണം എന്നതും ക്ഷീണിക്കാതെ")
HINDI_LONG = "अब हम एक बहुत लंबा उदाहरण देखते हैं जिसमें ढलान के साथ नीचे चलते हुए हर कदम को छोटा रखा जाता है ताकि हम न्यूनतम तक पहुँचें"
TAMIL_LONG = "இந்த வீடியோவில் கிரேடியன்ட் டிசென்ட் என்ற கருத்து மிகவும் எளிமையாக விளக்கப்படுகிறது, பொறுமையாகக் கேட்டால் எல்லா படிகளும் புரியும்"
CUE_TIME = re.compile(r"^(\d\d):(\d\d):(\d\d)[.,](\d{3}) --> (\d\d):(\d\d):(\d\d)[.,](\d{3})$")


def seconds(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def parse_times(line: str) -> tuple[float, float]:
    match = CUE_TIME.match(line)
    assert match, line
    return seconds(*match.groups()[:4]), seconds(*match.groups()[4:])


def seg(i: int, start: float, end: float, text: str) -> dict[str, Any]:
    return {"segment_id": f"s_{i:05d}", "start": start, "end": end, "text": text}


def check_cues(cues: list[Cue], segments: list[dict[str, Any]]) -> None:
    for cue in cues:
        flat = cue.text.replace("\n", " ")
        assert len(clusters(flat)) <= captions.MAX_CUE_CHARS, cue
        assert cue.end - cue.start <= captions.MAX_CUE_S + 1e-6 or " " not in flat, cue
        assert 1 <= len(cue.text.split("\n")) <= 2, cue
        assert cue.end > cue.start
        # never inside a grapheme cluster: the text re-segments to the same clusters, and no cue starts mid-cluster
        assert "".join(regex.findall(r"\X", cue.text)) == cue.text
        assert unicodedata.category(cue.text[0]) not in ("Mn", "Mc"), cue.text
    for sid in {c.segment_id for c in cues}:
        mine = [c for c in cues if c.segment_id == sid]
        source = next(s for s in segments if s["segment_id"] == sid)
        assert mine[0].start == pytest.approx(source["start"]) and mine[-1].end == pytest.approx(source["end"])
        for a, b in zip(mine, mine[1:]):
            assert a.end == pytest.approx(b.start)  # contiguous: the cues together cover the segment
        joined = " ".join(c.text.replace("\n", " ") for c in mine)
        assert joined.replace(" ", "") == re.sub(r"\s+", "", source["text"])  # nothing lost or added


def test_a_short_segment_is_one_cue_with_the_segments_times() -> None:
    segments = [seg(1, 1.0, 3.5, "Hello world"), seg(2, 4.0, 4.25, "ഇത് ശരിയാണ്")]
    cues = build_cues(segments)
    assert [(c.start, c.end, c.text, c.segment_id) for c in cues] == [(1.0, 3.5, "Hello world", "s_00001"),
                                                                       (4.0, 4.25, "ഇത് ശരിയാണ്", "s_00002")]


@pytest.mark.parametrize("text", [MALAYALAM_LONG, HINDI_LONG, TAMIL_LONG, "word " * 40, "x" * 200])
def test_long_segments_are_split_without_breaking_a_cluster(text: str) -> None:
    segments = [seg(1, 10.0, 12.0, text.strip()), seg(2, 20.0, 38.0, text.strip())]  # long text; long time
    cues = build_cues(segments)
    assert len(cues) > 2
    check_cues(cues, segments)


def test_a_segment_over_seven_seconds_is_split_even_when_short_in_text() -> None:
    segments = [seg(1, 0.0, 15.0, "One two three four five six seven eight nine ten")]
    cues = build_cues(segments)
    assert len(cues) >= 3 and all(c.end - c.start <= captions.MAX_CUE_S + 1e-6 for c in cues)
    check_cues(cues, segments)


def test_two_lines_at_most_and_balanced() -> None:
    cue = build_cues([seg(1, 0, 5, "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu")])[0]
    lines = cue.text.split("\n")
    assert len(lines) == 2 and abs(len(lines[0]) - len(lines[1])) < 12
    assert "\n" not in build_cues([seg(1, 0, 2, "short text")])[0].text


def test_a_conjunct_is_never_cut() -> None:
    word = "ക്ഷ" * 100  # consonant + virama + consonant, repeated: one 84+ cluster word with no spaces
    cues = build_cues([seg(1, 0, 6, word)])
    assert len(cues) >= 2
    for first, second in zip(cues, cues[1:]):
        assert not first.text.endswith("്"), "a cue ends on a virama: the conjunct would be cut"
        assert second.text[0] != "്"
    assert "".join(c.text for c in cues) == word


def test_webvtt_and_srt_are_valid() -> None:
    segments = [seg(1, 0.5, 3.0, "Fish & <chips>"), seg(2, 3725.25, 3731.5, "வணக்கம்"), seg(3, 40.0, 40.0, "instant"), seg(4, 41, 42, "  ")]
    cues = build_cues(segments)
    assert len(cues) == 3  # the blank segment has no cue
    vtt = webvtt(cues)
    assert vtt.startswith("WEBVTT\n\n") and vtt.endswith("\n")
    blocks = vtt.strip().split("\n\n")[1:]
    assert [parse_times(b.split("\n")[0]) for b in blocks][:2] == [(0.5, 3.0), (3725.25, 3731.5)]
    assert "Fish &amp; &lt;chips&gt;" in vtt and "01:02:05.250 --> 01:02:11.500" in vtt and "." in blocks[0].split("\n")[0]
    text = srt(cues)
    blocks = text.strip().split("\n\n")
    assert [b.split("\n")[0] for b in blocks] == ["1", "2", "3"]
    assert [parse_times(b.split("\n")[1]) for b in blocks][:2] == [(0.5, 3.0), (3725.25, 3731.5)]
    assert "00:00:00,500 --> 00:00:03,000" in text and "Fish & <chips>" in text  # SRT is not HTML-escaped


# The endpoints ------------------------------------------------------------------------------------------------------

SEGMENTS = [
    {"segment_id": "s_00001", "start": 0.0, "end": 4.5, "language": "en", "script": "Latn", "text": "Welcome to the lecture today",
     "engine": "whisper", "confidence": 0.8},
    {"segment_id": "s_00002", "start": 5.0, "end": 17.0, "language": "hi", "script": "Deva", "text": HINDI_LONG,
     "engine": "indicconformer", "confidence": None},
]


@pytest.fixture
def resolver(api_client: TestClient) -> PathResolver:
    return api_client.app.state.wele.resolver  # type: ignore[no-any-return,attr-defined]


@pytest.fixture
def video(make_video: Callable[..., str], resolver: PathResolver) -> str:
    video_id = make_video(status="ready", has_audio=1, title="My lecture: part 1")
    store = ArtifactStore(resolver)
    store.write(video_id=video_id, artifact_type="asr_segments", data={"segments": SEGMENTS})
    return video_id


def test_captions_for_the_original_view(api_client: TestClient, video: str) -> None:
    response = api_client.get(f"/api/v1/videos/{video}/captions.vtt")
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/vtt")
    body = response.text
    assert body.startswith("WEBVTT")
    cues = [b for b in body.strip().split("\n\n")[1:]]
    assert parse_times(cues[0].split("\n")[0]) == (0.0, 4.5) and cues[0].endswith("Welcome to the lecture today")
    assert len(cues) > 2  # the 12 s Hindi segment was split
    assert parse_times(cues[1].split("\n")[0])[0] == 5.0 and parse_times(cues[-1].split("\n")[0])[1] == 17.0


def test_srt_is_a_download(api_client: TestClient, video: str) -> None:
    response = api_client.get(f"/api/v1/videos/{video}/captions.srt", params={"view": "orig"})
    assert response.status_code == 200 and response.headers["content-type"].startswith("application/x-subrip")
    disposition = response.headers["content-disposition"]
    assert disposition.startswith("attachment;") and 'filename="My_lecture_part_1.orig.srt"' in disposition
    assert "filename*=UTF-8''My%20lecture%20part%201.orig.srt" in disposition
    assert response.text.startswith("1\n00:00:00,000 --> 00:00:04,500\nWelcome")


def test_a_view_that_is_not_cached_is_a_409_naming_the_translation_job(api_client: TestClient, video: str) -> None:
    response = api_client.get(f"/api/v1/videos/{video}/captions.vtt", params={"view": "ta"})
    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "E_NOT_READY" and error["details"]["view"] == "ta"
    job_id = error["details"]["job_id"]
    assert api_client.get(f"/api/v1/jobs/{job_id}").status_code == 200
    again = api_client.get(f"/api/v1/videos/{video}/captions.srt", params={"view": "ta"})
    assert again.status_code == 409 and again.json()["error"]["details"]["job_id"] == job_id  # the same job, not a new one


def test_captions_from_a_cached_translation_and_the_english_view(api_client: TestClient, resolver: PathResolver, video: str) -> None:
    store = ArtifactStore(resolver)
    asr = store.current(video, "asr_segments")
    assert asr is not None
    lines = [{"segment_id": s["segment_id"], "start": s["start"], "end": s["end"], "text": "மொழிபெயர்ப்பு " + s["segment_id"]} for s in SEGMENTS]
    store.write(video_id=video, artifact_type="transcript_translation", variant="ta", data={"target_language": "ta", "lines": lines},
                inputs=[asr.artifact_id])
    response = api_client.get(f"/api/v1/videos/{video}/captions.vtt", params={"view": "ta"})
    assert response.status_code == 200
    blocks = response.text.strip().split("\n\n")[1:]
    times = [parse_times(b.split("\n")[0]) for b in blocks]
    assert times[0] == (0.0, 4.5) and times[1][0] == 5.0 and times[-1][1] == 17.0  # the 12 s line is split in two cues
    assert blocks[0].endswith("மொழிபெயர்ப்பு s_00001")
    assert api_client.get(f"/api/v1/videos/{video}/captions.vtt", params={"view": "en"}).status_code == 409  # no pivot yet
    assert api_client.get(f"/api/v1/videos/{video}/captions.vtt", params={"view": "xx"}).status_code == 422
    assert api_client.get("/api/v1/videos/nope/captions.vtt").status_code == 404
