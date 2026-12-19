from context_asr.context import FileSource
from context_asr.pipeline import ContextualTranscriber, group_segments


def test_group_segments_cuts_only_at_pauses():
    segs = [{"start": 0, "end": 40}, {"start": 50, "end": 90}, {"start": 100, "end": 140}]
    assert group_segments(segs, max_len=100) == [(0, 90), (100, 140)]


def test_group_segments_hard_splits_long_stretch():
    assert group_segments([{"start": 0, "end": 250}], max_len=100) == [(0, 100), (100, 200), (200, 250)]


class FakeSegment:
    def __init__(self, text):
        self.text = text


class FakeModel:
    """Spells 'Daenerys' right only when the prompt contains it."""

    def __init__(self):
        self.prompts = []

    def transcribe(self, audio, initial_prompt=None, **kwargs):
        self.prompts.append(initial_prompt)
        name = "Daenerys" if initial_prompt and "Daenerys" in initial_prompt else "Denaris"
        return [FakeSegment(f" On Game of Thrones, {name} rules.")], None


def _run(use_context):
    import numpy as np

    t = ContextualTranscriber(model=FakeModel(), source=FileSource({"Game of Thrones": ["Daenerys"]}))
    t._chunks = lambda audio: [(0, 16000)]
    return t, t.transcribe(np.zeros(16000, dtype=np.float32), use_context=use_context)


def test_refine_pass_uses_new_context():
    t, result = _run(use_context=True)
    assert "Daenerys" in result.text
    assert result.chunks[0]["refined"] is True
    assert len(t.model.prompts) == 2


def test_baseline_skips_lookup():
    t, result = _run(use_context=False)
    assert "Denaris" in result.text
    assert len(t.model.prompts) == 1


class MishearingModel:
    """Says the topic in chunk 1, mishears a glossary name in chunk 2."""

    def __init__(self):
        self.calls = 0

    def transcribe(self, audio, initial_prompt=None, **kwargs):
        self.calls += 1
        text = " We love Game of Thrones." if self.calls <= 2 else " Then Brand Stark spoke."
        return [FakeSegment(text)], None


class NoLookups:
    def related_terms(self, entity):
        assert entity == "Game of Thrones", f"unexpected lookup: {entity}"
        return ["Bran Stark", "Westeros"]


def test_near_miss_resolves_locally_and_is_corrected():
    import numpy as np

    t = ContextualTranscriber(model=MishearingModel(), source=NoLookups())
    t._chunks = lambda audio: [(0, 16000), (16000, 32000)]
    result = t.transcribe(np.zeros(32000, dtype=np.float32))
    assert result.chunks[1]["text"] == "Then Bran Stark spoke."
    assert result.chunks[1]["corrections"] == {"Brand Stark": "Bran Stark"}
    assert result.chunks[1]["refined"] is False


class ScriptedModel:
    """Returns the same transcript for every decode, and records the prompts."""

    def __init__(self, text):
        self.text, self.prompts = text, []

    def transcribe(self, audio, initial_prompt=None, **kwargs):
        self.prompts.append(initial_prompt)
        return [FakeSegment(self.text)], None


def _run_once(text, source):
    import numpy as np

    t = ContextualTranscriber(model=ScriptedModel(text), source=source)
    t._chunks = lambda audio: [(0, 16000)]
    return t, t.transcribe(np.zeros(16000, dtype=np.float32))


def test_lowercase_topic_is_found_through_terms_file_keys():
    # Recorded from Whisper small on a Hindi-accented voice: the opening came out lowercase.
    text = " game of thrones is still the best show I have ever watched."
    t, result = _run_once(text, FileSource({"Game of Thrones": ["Daenerys Targaryen"]}))
    assert result.chunks[0]["new_topics"] == ["Game of Thrones"]
    assert result.chunks[0]["refined"] is True
    assert "Daenerys Targaryen" in t.model.prompts[1]


class RecordingSource:
    """A source with no key list (like Wikipedia): knows one entity, records every lookup."""

    def __init__(self, terms):
        self.terms, self.asked = terms, []

    def related_terms(self, entity):
        self.asked.append(entity)
        return self.terms.get(entity, [])


def test_lookup_miss_retries_without_leading_words():
    # Recorded from Whisper small: it capitalized "Watching", so the run was one word too long.
    source = RecordingSource({"Game of Thrones": ["Daenerys Targaryen"]})
    t, result = _run_once(" Last night I finally finished Watching Game of Thrones.", source)
    assert result.chunks[0]["new_topics"] == ["Game of Thrones"]
    assert source.asked == ["Watching Game of Thrones", "Game of Thrones"]


def test_retry_skips_connectors_and_lone_stopwords():
    source = RecordingSource({})
    _run_once(" Then we saw Watching The Wire of Baltimore.", source)
    # Not "of Baltimore" (starts on a connector), not "The" alone.
    assert source.asked == ["Watching The Wire of Baltimore", "The Wire of Baltimore", "Wire of Baltimore", "Baltimore"]


def test_retry_mentions_a_live_topic_instead_of_looking_it_up():
    source = RecordingSource({"Game of Thrones": ["Daenerys Targaryen"]})
    _, result = _run_once(" We love Game of Thrones. Watching Game of Thrones again.", source)
    assert result.chunks[0]["new_topics"] == ["Game of Thrones"]
    assert source.asked == ["Game of Thrones", "Watching Game of Thrones"]


def test_vad_cuts_at_short_pauses(monkeypatch):
    # With faster-whisper's 2 s default, normal speech was one long segment, so every
    # chunk was a hard 15 s cut, often mid-word. Half-second pauses are cut points.
    import faster_whisper.vad as vad

    seen = {}
    sr = 16000

    def fake_vad(audio, options):
        seen["min_silence"] = options.min_silence_duration_ms
        return [{"start": 0, "end": int(3.9 * sr)}, {"start": int(3.9 * sr), "end": int(11.7 * sr)},
                {"start": int(11.7 * sr), "end": int(17.8 * sr)}]

    monkeypatch.setattr(vad, "get_speech_timestamps", fake_vad)
    t = ContextualTranscriber(model=ScriptedModel(""))
    assert t._chunks(None) == [(0, int(11.7 * sr)), (int(11.7 * sr), int(17.8 * sr))]
    assert seen["min_silence"] == 500


def test_two_spellings_of_one_topic_share_it():
    # The terms file key is "Formula 1"; Whisper wrote "Formula One". Same terms, one topic.
    t, result = _run_once(" Did you watch the Formula One race?", FileSource({"Formula 1": ["Monza"]}))
    assert result.chunks[0]["new_topics"] == ["Formula 1"]
