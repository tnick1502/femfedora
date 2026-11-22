# MUSA 2022: признаки аденомиоза

MUSA 2022: признаки аденомиоза.

Группа: **Анализы, измерения и врачебное обследование**. Российская подборка: **не включён**.

## Повторный аудит

[Индивидуальное заключение](AUDIT.md) и [контрольные суммы проверенной версии](audit.json). Замечания, исправления и ограничения указаны отдельно; клинический допуск не подтверждён.

## Состав комплекта

- [function.py](function.py) — единственная реализация с типами, валидацией и docstring.
- [form.yaml](form.yaml) — русские вопросы, варианты, правила ответов, единицы и привязка к аргументам.
- [results.yaml](results.yaml) — формула, все ветви вывода, направление шкалы и ограничения.
- [example_answers.json](example_answers.json) и [example_result.json](example_result.json) — синтетические вход и выход.
- [test_cases.json](test_cases.json) — 7 ручных проверок; [test_function.py](test_function.py) запускает их.
- [materials.json](materials.json) — источники, локальные пути, происхождение изображений и SHA-256.
- [assets/guide.svg](assets/guide.svg) — наглядная схема правил.

- [assets/atlas.html](assets/atlas.html) — галерея исходных иллюстраций с русскими подписями.

## Назначение и область применения

Прямые и косвенные УЗ-признаки вводит специалист; их объединение не является валидированной вероятностной моделью диагноза.

Прямые и косвенные УЗ-признаки вводит специалист; их объединение не является валидированной вероятностной моделью диагноза. Неизвестный результат указывайте явно; пропуск не равен нулю. Категория «только косвенные» требует, чтобы все три прямых признака были оценены и отсутствовали. Неизвестный прямой признак сохраняет недостаточность данных.

**Период:** По клиническому протоколу и дате обследования

## Входные данные

Допустимые интервалы ниже — ограничения программного ввода, а не референсные интервалы или границы безопасности. Глубокие взаимные проверки записаны в YAML и функции.

| Поле → параметр | Вопрос | Тип, единицы, допустимые ответы |
|---|---|---|
| signs_myometrial_cysts → ['signs', 'myometrial_cysts'] | Выявлены ли кисты миометрия? | boolean; null разрешён; True — Да; False — Нет; None — Неизвестно / результата нет |
| signs_hyperechogenic_islands → ['signs', 'hyperechogenic_islands'] | Выявлены ли гиперэхогенные островки в миометрии? | boolean; null разрешён; True — Да; False — Нет; None — Неизвестно / результата нет |
| signs_subendometrial_lines_or_buds → ['signs', 'subendometrial_lines_or_buds'] | Выявлены ли субэндометриальные эхогенные линии или почки? | boolean; null разрешён; True — Да; False — Нет; None — Неизвестно / результата нет |
| signs_globular_uterus → ['signs', 'globular_uterus'] | Имеет ли матка шаровидную форму? | boolean; null разрешён; True — Да; False — Нет; None — Неизвестно / результата нет |
| signs_asymmetrical_thickening → ['signs', 'asymmetrical_thickening'] | Есть ли асимметрия толщины стенок миометрия? | boolean; null разрешён; True — Да; False — Нет; None — Неизвестно / результата нет |
| signs_fan_shaped_shadowing → ['signs', 'fan_shaped_shadowing'] | Есть ли веерообразные акустические тени? | boolean; null разрешён; True — Да; False — Нет; None — Неизвестно / результата нет |
| signs_translesional_vascularity → ['signs', 'translesional_vascularity'] | Есть ли сосуды, проходящие через измененный участок? | boolean; null разрешён; True — Да; False — Нет; None — Неизвестно / результата нет |
| signs_irregular_junctional_zone → ['signs', 'irregular_junctional_zone'] | Есть ли неровность переходной зоны? | boolean; null разрешён; True — Да; False — Нет; None — Неизвестно / результата нет |
| signs_interrupted_junctional_zone → ['signs', 'interrupted_junctional_zone'] | Есть ли прерывистость переходной зоны? | boolean; null разрешён; True — Да; False — Нет; None — Неизвестно / результата нет |

**Фиксированные аргументы:** `{}`.


## Оценка и вывод

Разделить 9 экспертных признаков MUSA 2022 на 3 прямых и 6 косвенных.

**Выход:** категория и перечень находок.

| Условие | Код / поле | Вывод |
|---|---|---|
| Есть хотя бы один прямой признак; приоритет | `direct_features_present` | Выявлены прямые признаки MUSA; заключение требует экспертной оценки всей картины. |
| Все три прямых признака оценены как False; известен хотя бы один косвенный | `indirect_features_only` | Выявлены только косвенные признаки; они сами по себе не подтверждают аденомиоз. |
| Прямых положительных нет, но прямой признак неизвестен; либо положительных нет при других пропусках | `insufficient_data` | Описание неполное; отсутствие признаков не устанавливается. |
| Все признаки оценены и отрицательны | `no_features_endorsed` | В представленных данных признаки MUSA не отмечены; заболевание не исключено. |

**Пропуски:** Полный словарь ключей; неизвестное явно None. Известные находки сохраняются.

Прямые: myometrial_cysts, hyperechogenic_islands, subendometrial_lines_or_buds. Косвенные: globular_uterus, asymmetrical_thickening, fan_shaped_shadowing, translesional_vascularity, irregular_junctional_zone, interrupted_junctional_zone. Это экспертный ввод, не анализ УЗ-снимка.

Точные варианты и пример результата: [results.yaml](results.yaml), [example_result.json](example_result.json).

## Российские клинические рекомендации

Сводка MUSA 2022 не является автоматически российской диагностической шкалой.

Статус и ограничения подтверждения относятся к конкретной версии источника, а не к любому упоминанию похожего теста в России. Перечень: [реестр российской подборки](../../../evidence/russian_guidelines.json).

## Источники и визуальные материалы

- [MUSA consensus, revised definitions of adenomyosis, 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9328356/); [локальная копия](../../../../../research/sources/clinical_rules/guidelines/musa_2022.html). Роль: algorithm_primary_source.

| Материал | Назначение |
|---|---|
| [Схема формулы и правил вывода](assets/guide.svg) | explanatory_diagram_not_validated_scale |
| [Кисты миометрия](assets/musa_2.svg) | site_schematic_not_ultrasound |
| [Гиперэхогенные островки](assets/musa_3.svg) | site_schematic_not_ultrasound |
| [Субэндометриальные линии](assets/musa_5.svg) | site_schematic_not_ultrasound |
| [Асимметричное утолщение](assets/musa_1.svg) | site_schematic_not_ultrasound |
| [Веерообразные тени](assets/musa_4.svg) | site_schematic_not_ultrasound |
| [Транслезионные сосуды](assets/musa_6.svg) | site_schematic_not_ultrasound |
| [Прерванная переходная зона](assets/musa_8.svg) | site_schematic_not_ultrasound |
| [Нерегулярная переходная зона](assets/musa_9.svg) | site_schematic_not_ultrasound |
| [Шаровидная матка](assets/musa_10.svg) | site_schematic_not_ultrasound |
| [Галерея с русскими подписями](assets/atlas.html) | local_gallery |

Архивные формы с выявленным расхождением не являются эталоном. Русские подписи переноса баллов не объявлены валидированным переводом. Роль и источник каждого рисунка видимы в materials.json; права сохраняются за правообладателями.

## Запуск и проверки

Используется пакет целиком: общая строгая валидация и зависимости описаны в импортах function.py. Один извлечённый файл не является автономной библиотекой.

Из корня проекта:

```bash
python -m pytest src/clinical_rules/clinical/objective_data/assess_musa_features/test_function.py -q
python tools/demo_clinical_forms.py --form assess_musa_features
```

Runtime: Python 3.11+, PyYAML для YAML-форм; pytest для проверок. Расчёты не используют обученную ML-модель и не требуют сети.

Проверки показывают соответствие реализации записанным правилам и арифметике. Независимая клиническая валидация реализации и её допуск как медицинского ПО не подтверждены.
