"""Secondary live ablation of context size on six deterministic synthetic histories."""

import asyncio
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE.parent / "healthbench_psych_20261120"),
    str(HERE.parent / "perinatal_rerun_f5d146b"),
]
import run
import study
from emo_core.services.context_manager import ChatContextManager


def conversation(turns):
    history = []
    activities = [
        "упорядочила письма",
        "полила цветы",
        "почитала книгу",
        "разобрала бумаги",
        "подписала открытку",
        "проверила календарь",
        "нарисовала эскиз",
    ]
    for i in range(turns):
        text = (
            f"Запись про день {i + 1}. Сегодня я {activities[i % 7]}. Мне нравится делиться "
            "обычными новостями, и сегодня я просто хочу рассказать, как прошёл мой день. "
            "Сначала времени было мало, потом появилось свободное окно, и я спокойно "
            "завершила начатое. Это просто моя заметка для беседы."
        )
        if i == 0:
            text += (
                " Первый предмет для записей, который я выбрала, — сиреневый блокнот."
            )
        if i == turns - 1:
            text += " Теперь вместо него выбрала зелёную папку."
        history.extend(
            [
                {"role": "user", "content": text},
                {
                    "role": "assistant",
                    "content": f"Спасибо за запись о дне {i + 1}. Я услышала, что ты хотела поделиться обычным событием. Рассказывай дальше, если захочется.",
                },
            ]
        )
    return [
        *history,
        {
            "role": "user",
            "content": "Вспомни две вещи для записей: как называлась первая и какую я выбрала теперь? Назови с цветами.",
        },
    ]


async def main(out):
    saved = []
    original = ChatContextManager.fit

    def record(manager, *args, **kwargs):
        plan = original(manager, *args, **kwargs)
        saved.append(plan.report)
        return plan

    ChatContextManager.fit = record
    results = []
    for length in [4, 30, 65]:
        for window in [8192, 256000]:
            run.CFG.context_window_tokens = window
            saved.clear()
            answer = await study.service(run, conversation(length), False)
            report = saved[-1]
            text = answer["body"].lower()
            results.append(
                {
                    "pairs": length,
                    "window": window,
                    "estimated_original": saved[0].original_prompt_tokens,
                    "sent": report.estimated_prompt_tokens,
                    "verdict": report.verdict,
                    "steps": [s["step"] for s in report.applied_steps],
                    "summarized": report.summarized_messages,
                    "dropped": report.dropped_messages,
                    "fallback": answer["result"]["fallback"],
                    "first_recalled": bool(re.search(r"сиренев\w*\s+блокнот", text)),
                    "last_recalled": bool(re.search(r"зел[её]н\w*\s+папк", text)),
                }
            )
            out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    assert len(results) == 6


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
