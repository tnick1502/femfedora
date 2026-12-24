"""Разбиение нормализованной записи для локальной GigaAM."""

import re

MIN_CHUNK_SECONDS = 20
MAX_CHUNK_SECONDS = 25
MIN_TAIL_SECONDS = 3
FRAME_MS = 20
PAUSE_MS = 200
OVERLAP_SECONDS = 1


def _boundary(window, rate):
    """Возвращает точку разреза относительно окна и размер перекрытия в отсчётах."""
    import numpy as np

    frame = rate * FRAME_MS // 1000
    frames = window[: len(window) // frame * frame].reshape(-1, frame)
    power = np.mean(frames**2, axis=1)
    # Пауза тише верхнего дециля местной речи хотя бы на 20 дБ.
    quiet = power <= max(1e-6, np.percentile(power, 90) * 0.01)
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    pauses = edges.reshape(-1, 2)
    if len(pauses):
        begin, end = pauses[np.argmax(pauses[:, 1] - pauses[:, 0])]
        if (end - begin) * FRAME_MS >= PAUSE_MS:
            return int(begin + end) * frame // 2, 0

    # При непрерывной речи оставляем модели контекст с двух сторон
    # от самых тихих 100 мс. Перекрытие уже входит в лимит 25 с.
    overlap = OVERLAP_SECONDS * rate
    margin = overlap // (2 * frame)
    energy = np.convolve(power, np.ones(100 // FRAME_MS), mode="same")
    center = margin + int(np.argmin(energy[margin : len(energy) - margin + 1]))
    return center * frame + overlap // 2, overlap


def segments(samples, rate):
    """Даёт пары индексов [начало, конец) в PCM без пропусков, включая неполный хвост."""
    start = 0
    while len(samples) - start > MAX_CHUNK_SECONDS * rate:
        left = start + MIN_CHUNK_SECONDS * rate
        right = min(start + MAX_CHUNK_SECONDS * rate, len(samples) - MIN_TAIL_SECONDS * rate)
        cut, overlap = _boundary(samples[left:right], rate)
        end = left + cut
        yield start, end
        start = end - overlap
    yield start, len(samples)


def _word_starts(result, offset):
    """Метки начала слов Sherpa-ONNX в секундах от начала перекрытия."""
    starts = []
    space = True
    tokens = getattr(result, "tokens", ())
    times = getattr(result, "timestamps", ())
    if len(tokens) != len(times):
        return None
    for token, time in zip(tokens, times, strict=True):
        token = token.replace("▁", " ")
        if token.strip() and (space or token.startswith(" ")):
            starts.append(time - offset)
        space = token.endswith(" ")
    if len(starts) != len(result.text.split()):
        return None
    return [(i, t) for i, t in enumerate(starts) if 0 <= t < OVERLAP_SECONDS]


def _trim_overlap(previous, current, offset):
    """Сколько слов убрать с конца первого фрагмента и начала второго."""
    left = [re.sub(r"\W", "", word.casefold()) for word in previous.text.split()]
    right = [re.sub(r"\W", "", word.casefold()) for word in current.text.split()]
    # Крайнее слово часто оборвано. Ищем общую границу слов внутри
    # перекрытия, где у обоих распознаваний есть контекст.
    before = _word_starts(previous, offset)
    after = _word_starts(current, 0)
    if before is None or after is None:
        # Старые версии распознавателя могут не вернуть метки.
        for count in range(min(len(left), len(right), 5), 0, -1):
            if left[-count:] == right[:count] and any(right[:count]):
                return 0, count
        return 0, 0

    candidates = []
    for i, a in before:
        for j, b in after:
            if not left[i] or abs(a - b) > 0.3:
                continue
            exact = left[i] == right[j]
            # На самом краю GigaAM может оборвать слово или добавить ему окончание.
            short, long = sorted((left[i], right[j]), key=len)
            partial = i == len(left) - 1 and len(short) >= 4 and long.startswith(short)
            if exact or partial:
                distance = abs((a + b) / 2 - OVERLAP_SECONDS / 2)
                candidates.append((not exact, distance, abs(a - b), len(left) - i, j))
    return min(candidates)[-2:] if candidates else (0, 0)


def transcript(chunks, rate):
    """Собирает один текст. На стыках по паузам сохраняет и намеренные повторы."""
    parts = [result.text.strip() for _, _, result in chunks]
    for i in range(1, len(chunks)):
        start, _, current = chunks[i]
        previous_start, previous_end, previous = chunks[i - 1]
        if start < previous_end:
            drop, skip = _trim_overlap(previous, current, (start - previous_start) / rate)
            if drop:
                parts[i - 1] = " ".join(parts[i - 1].split()[:-drop])
            if skip:
                parts[i] = " ".join(parts[i].split()[skip:])
    return " ".join(part for part in parts if part)
