from types import SimpleNamespace

import numpy as np
import pytest

from emo_core.audio.gigaam import GigaAM
from emo_core.audio.gigaam_segments import segments, transcript
from emo_core.audio.normalize import Recording
from emo_core.core.exceptions import ProviderUnavailable

RATE = 16000


@pytest.mark.parametrize("seconds", [0.5, 20, 23, 25])
def test_short_recordings_are_not_split(seconds):
    samples = np.zeros(int(seconds * RATE), dtype=np.float32)
    assert list(segments(samples, RATE)) == [(0, len(samples))]


def test_longest_pause_in_each_window_wins_even_with_background_noise():
    samples = np.full(60 * RATE, 0.1, dtype=np.float32)
    samples[5 * RATE : 12 * RATE] = 0  # слишком рано
    samples[20 * RATE : int(20.3 * RATE)] = 0
    samples[21 * RATE : 22 * RATE] = 0.003
    samples[45 * RATE : 46 * RATE] = 0
    cuts = list(segments(samples, RATE))
    assert [(a / RATE, b / RATE) for a, b in cuts] == [(0, 21.5), (21.5, 45.5), (45.5, 60)]


@pytest.mark.parametrize("length", [25 * RATE + 1, 26 * RATE, 45 * RATE, 50 * RATE + 1, 60 * RATE])
@pytest.mark.parametrize("level", [0, 0.2])
def test_chunks_are_bounded_and_cover_every_sample(length, level):
    cuts = list(segments(np.full(length, level, dtype=np.float32), RATE))
    assert 2 <= len(cuts) <= 3
    assert cuts[0][0] == 0 and cuts[-1][1] == length
    assert 3 * RATE <= cuts[-1][1] - cuts[-1][0] <= 25 * RATE
    for (start, end), (next_start, _) in zip(cuts[:-1], cuts[1:], strict=True):
        assert 20 * RATE <= end - start <= 25 * RATE
        assert end - next_start == (RATE if level else 0)


def test_no_pause_uses_quietest_point_with_context_within_25s():
    samples = np.full(40 * RATE, 0.1, dtype=np.float32)
    samples[24 * RATE : int(24.1 * RATE)] = 0
    (_, end), (start, _) = segments(samples, RATE)
    assert end - start == RATE
    assert 24 < (start + end) / (2 * RATE) < 24.1


def test_join_uses_timestamped_word_boundary_inside_overlap_with_partial_words():
    left = SimpleNamespace(
        text="Я иду домой за прод",
        tokens=[" Я", " и", "ду", " дом", "ой", " ", "за", " про", "д"],
        timestamps=[18, 19, 19.2, 19.9, 20.2, 20.35, 20.4, 20.6, 20.8],
    )
    right = SimpleNamespace(
        text="Мой за продуктами.",
        tokens=[" М", "ой", " за", " про", "дук", "тами", "."],
        timestamps=[0, 0.2, 0.5, 0.7, 0.85, 1.1, 1.3],
    )
    assert transcript([(0, 21, left), (20, 40, right)], 1) == "Я иду домой за продуктами."


def test_only_overlapping_chunks_drop_a_repeated_phrase_without_timestamps():
    first = SimpleNamespace(text="Хочу домой.")
    second = SimpleNamespace(text="Хочу домой. Уже поздно.")
    assert transcript([(0, 21, first), (20, 26, second)], 1) == "Хочу домой. Уже поздно."
    assert (
        transcript([(0, 21, first), (21, 26, second)], 1) == "Хочу домой. Хочу домой. Уже поздно."
    )


@pytest.mark.parametrize(
    "last,first,time,expected",
    [
        ("не", "недавно", 20.5, "не недавно"),
        ("очень", "очень", 19.9, "очень очень"),
        ("очень", "очень", 20.1, "очень очень"),
        ("пого", "поговорить", 20.45, "поговорить"),
        ("говоритьто", "говорить", 20.45, "говорить"),
    ],
)
def test_timestamped_overlap_preserves_distinct_words_and_completes_cut_words(
    last, first, time, expected
):
    left = SimpleNamespace(text=last, tokens=["▁" + last], timestamps=[time])
    right = SimpleNamespace(text=first, tokens=["▁" + first], timestamps=[0.5])
    assert transcript([(0, 21, left), (20, 27, right)], 1) == expected


async def test_local_adapter_rejects_long_recording_before_starting_worker(config):
    model = GigaAM(config)
    with pytest.raises(ProviderUnavailable, match="gigaam_recording_too_long"):
        await model.transcribe(Recording(bytes(2 * (60 * RATE + 1))))
    assert model.running is None
