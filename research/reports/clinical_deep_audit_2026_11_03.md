# Повторный глубокий аудит 40 клинических функций

Дата: 3 ноября 2026 года. [Каталог комплектов](../../src/clinical_rules/clinical/README.md).

Аудит завершён для всех 40 основных функций; проверены также структура, ввод и запуск всех 53 действующих форм. Для каждой основной функции сохранены AUDIT.md и audit.json с точным местом подтверждения, выводами, замечаниями, ограничениями и контрольными суммами проверенной реализации.

Обнаружено 15 групп замечаний: 10 исправлены в коде, формах или документации; для трёх архивных бланков устранено представление как эталона; спорные входы POP-Q защищены блокировкой для ручной оценки; ограничение оригинального материала Wong–Baker явно сохранено. Независимая врачебная подпись и клиническая валидация не проводились.

## Существенные результаты

- **MUSA:** при известном косвенном и неизвестном прямом признаке результат больше не говорит «только косвенные». Сохраняются недостаточность данных и известные находки. Версия правила повышена до v2.
- **ID Migraine:** в вопрос возвращено ограничение деятельности на один день или более. Любое краткое неудобство не подменяет исходный критерий.
- **Ввод баллов:** bytearray и memoryview отклоняются; последовательность байтов не становится медицинской анкетой.
- **PEDT / EPDS / PFDI-20:** архивные PDF содержат несовпадающие границы, трактовки или якоря. Они переименованы в archived_site_form.pdf и помечены clinical_scoring_reference=false.
- **PISQ-12:** найден официальный erratum Rogers 2004; восстановлены частоты первого пункта и приложено исправление.
- **POP-Q:** спорное сочетание сохранённой D и более низкой C не превращается в автоматическую стадию. Поднимается понятная ошибка с требованием ручного стадирования. Это ограничение реализации, а не самостоятельно установленная медицинская норма.
- **RMI I / КТГ:** проверены документы NICE редакции 2026; уточнено определение менопаузы, дата версии NG229 и допустимые цвета схваток.
- **Источники-изображения:** UFS-QOL действительно содержит руководство в приложении B, а PFDI/PFIQ — полные формы в приложении статьи. Эти страницы проверены визуально и приложены отдельно. Первоначальное подозрение об отсутствии руководства UFS-QOL не подтвердилось.

## Все замечания

| Код | Приоритет | Состояние | Содержание |
|---|---|---|
| D01 | P2 | fixed | Бинарные буферы принимались за последовательность баллов; bytearray и memoryview теперь отклоняются. |
| D02 | P1 | fixed | MUSA: косвенная находка при неизвестном прямом признаке ошибочно называлась «только косвенные»; теперь сохраняется insufficient_data. |
| D03 | P1 | fixed | ID Migraine: восстановлен отсутствовавший в YAML порог ограничения деятельности на один день или более. |
| D04 | P1 | mitigated | PEDT: строгие знаки >11/<8 архивного сайта несовместимы с первичным ключом; бланк явно архивный, код остаётся ≤8/9–10/≥11. |
| D05 | P1 | mitigated | EPDS: порог 12 и трактовка пункта 10 в PDF сайта не соответствуют выбранным версиям; бланк не служит эталоном. |
| D06 | P1 | mitigated | PFDI-20: архивный перевод частоты не заменяет исходный bother; добавлен оригинальный ключ и предупреждение. |
| D07 | P2 | fixed | ICIQ: варианты частоты/объёма расшифрованы; отсутствие нуля в архивном PDF явно отмечено. |
| D08 | P2 | fixed | PISQ-12: найден и применён официальный erratum 2004 для вариантов первого пункта; исправление приложено. |
| D09 | P2 | fixed | UFS-QOL: уточнено расположение руководства внутри статьи — Appendix B, PDF11/печатная25; проверена картинка таблицы. |
| D10 | P1 | mitigated_requires_expert_resolution | POP-Q: спорный апикальный критерий C/D не разрешён догадкой; такой ввод блокируется для ручного стадирования. |
| D11 | P2 | fixed | RMI I: определение менопаузы дополнено точным контекстом NICE; полный первоисточник редакции 2026 сохранён. |
| D12 | P2 | fixed | PFIQ-7: уточнены порог поездок дальше 30 минут от дома и тема разочарования. |
| D13 | P2 | documented_limit | Wong–Baker: зафиксированы самооценка, понимание инструкции и официальный оригинал; самодельный атлас не создавался. |
| D14 | P2 | fixed | КТГ: docstring больше не предлагает недопустимую красную категорию схваток. |
| D15 | P2 | fixed | Симптоматическая ветвь ПР NICE: в русском выводе явно указан горизонт ближайших 48 часов. |

P1 означает возможность существенно неверной интерпретации или незаметной потери важного условия. P2 — ошибки контракта, указателей, вариантов или ясности. Состояние mitigated означает, что опасная неоднозначность разграничена или блокируется; это не подтверждение исходного бланка.

## Подход к проверке

Проверялись публикация и версия, популяция, временной контекст, формула, направление балла, знаки границ, пропуски, приоритеты сигналов, единицы, типы, порядок полей и пунктов, исходные изображения и ограничения языка. Диапазоны ввода не выдаются за медицинскую норму. Результаты и схемы обновлены вместе с кодом.

Новые локальные первоисточники: официальный erratum PISQ-12, полный NICE CG122 2026 и вопросы ID Migraine от National Headache Foundation. Для страниц с визуальными таблицами использовалась проверка изображений. Ссылка на приложение без чтения страницы не считалась достаточной проверкой.

## Программные доказательства

- **3,189,992 контрольных вызовов** по независимым ожидаемым правилам, ручным случаям, сеткам и конечным переборам.
- EPDS: все 4^10 полных векторов для адаптера и двух протоколов; неполные ответы отдельно проверены на фиксированной воспроизводимой выборке. Поэтому общий счётчик не означает столько же независимых пациентов или разных клинических исследований.
- MUSA: все 3^9 сочетаний положительных, отрицательных и неизвестных признаков.
- SHIM: все 6480 допустимых векторов; PEDT: все 3125; КТГ: все 54 допустимые цветовые комбинации. В других функциях проверены достижимые суммы, каждый пункт подшкал, границы и сетки факторов.
- Формы: 438 полей, 53 сквозных запусков, 4074 отклонений недопустимых значений, 80 проверок ошибочного оформления анализов и 1456 проверок заявленных вариантов.
- Проверка чувствительности ручных тестов: обнаруживаются 79 из 79 выбранных изменений знаков порогов. Исходники не менялись: мутанты создавались в памяти. Ранее 10 изменений не выявлялись; добавлены изолированные граничные случаи.
- Достигнуты все 432 учитываемые исполняемые строковые позиции в 40 функциях. Это **строковое**, не веточное покрытие; оно не является доказательством полноты медицинского алгоритма.
- Обычные unit-тесты: **715 медицинского набора**, **842 во всём проекте и 11 subtests**, все успешно. В проекте остаётся прежнее предупреждение joblib об определении физических ядер, не связанное с этими функциями.
- В 40 папках теперь 299 ручных случаев. Их ожидания не снимаются автоматически с реализации; отдельные example_result.json являются только снимками формата результата.

Воспроизведение:

```bash
python tools/deep_audit_clinical_rules.py --exhaustive-epds
python tools/mutation_check_clinical_thresholds.py
python tools/validate_clinical_rules.py --all-unit
```

Протоколы:

- [Расширенные проверки и SHA-256](clinical_deep_audit_checks_2026_11_03.json).
- [Проверка чувствительности к пороговым изменениям](clinical_threshold_mutations_2026_11_03.json).
- [Полный unit-прогон](clinical_rules_validation_2026_11_03.json).
- [Машиночитаемый аудит всех 40](../../src/clinical_rules/evidence/deep_audit.json).

## Индивидуальные заключения

| Функция | Заключение | Замечания | Контрольных вызовов |
|---|---|---|
| `calculate_bmi` | [ИМТ взрослого человека](../../src/clinical_rules/clinical/objective_data/calculate_bmi/AUDIT.md) | Конкретный дефект не выявлен; ограничения сохранены | 11 |
| `calculate_free_androgen_index` | [Индекс свободных андрогенов](../../src/clinical_rules/clinical/objective_data/calculate_free_androgen_index/AUDIT.md) | Конкретный дефект не выявлен; ограничения сохранены | 19 |
| `calculate_rmi_i` | [RMI I: стратификация придаткового образования](../../src/clinical_rules/clinical/mixed/calculate_rmi_i/AUDIT.md) | D11 | 198 |
| `calculate_ferriman_gallwey` | [Модифицированная шкала Ферримана–Галлвея](../../src/clinical_rules/clinical/objective_data/calculate_ferriman_gallwey/AUDIT.md) | D01 | 49 |
| `calculate_pedt` | [PEDT: выраженность признаков преждевременной эякуляции](../../src/clinical_rules/clinical/questionnaires/calculate_pedt/AUDIT.md) | D01, D04 | 3132 |
| `calculate_ams` | [AMS: симптомы стареющего мужчины](../../src/clinical_rules/clinical/questionnaires/calculate_ams/AUDIT.md) | D01 | 1182 |
| `calculate_shim` | [Оригинальный SHIM/IIEF-5](../../src/clinical_rules/clinical/questionnaires/calculate_shim/AUDIT.md) | D01 | 6493 |
| `calculate_id_migraine` | [ID Migraine: скрининг мигрени](../../src/clinical_rules/clinical/questionnaires/calculate_id_migraine/AUDIT.md) | D01, D03 | 13 |
| `calculate_epds` | [EPDS: скрининг перинатальной депрессии](../../src/clinical_rules/clinical/questionnaires/calculate_epds/AUDIT.md) | D01, D05 | 2098022 |
| `score_epds_response_positions` | [Кодирование стандартной формы EPDS](../../src/clinical_rules/clinical/questionnaires/score_epds_response_positions/AUDIT.md) | D01 | 1048580 |
| `calculate_iciq_ui_sf` | [ICIQ-UI SF: выраженность недержания мочи](../../src/clinical_rules/clinical/questionnaires/calculate_iciq_ui_sf/AUDIT.md) | D07 | 267 |
| `calculate_pfdi20` | [PFDI-20: симптомы тазового дна](../../src/clinical_rules/clinical/questionnaires/calculate_pfdi20/AUDIT.md) | D01, D06 | 149 |
| `calculate_pfiq7` | [PFIQ-7: влияние симптомов тазового дна на жизнь](../../src/clinical_rules/clinical/questionnaires/calculate_pfiq7/AUDIT.md) | D01, D12 | 89 |
| `calculate_pisq12` | [PISQ-12: сексуальная функция при пролапсе/недержании](../../src/clinical_rules/clinical/questionnaires/calculate_pisq12/AUDIT.md) | D01, D08 | 305 |
| `calculate_pain_nrs` | [NRS-11: интенсивность боли](../../src/clinical_rules/clinical/questionnaires/calculate_pain_nrs/AUDIT.md) | Конкретный дефект не выявлен; ограничения сохранены | 14 |
| `calculate_wong_baker` | [Wong-Baker FACES: самооценка боли](../../src/clinical_rules/clinical/questionnaires/calculate_wong_baker/AUDIT.md) | D13 | 13 |
| `calculate_ufs_qol` | [UFS-QOL: симптомы миомы и качество жизни](../../src/clinical_rules/clinical/questionnaires/calculate_ufs_qol/AUDIT.md) | D01, D09 | 41 |
| `calculate_sf_mpq2` | [SF-MPQ-2: характеристики боли](../../src/clinical_rules/clinical/questionnaires/calculate_sf_mpq2/AUDIT.md) | D01 | 26 |
| `calculate_gestational_days` | [Срок недели+дни → дни](../../src/clinical_rules/clinical/objective_data/calculate_gestational_days/AUDIT.md) | Конкретный дефект не выявлен; ограничения сохранены | 326 |
| `calculate_due_date` | [ПДР по уже установленной датировке](../../src/clinical_rules/clinical/objective_data/calculate_due_date/AUDIT.md) | Конкретный дефект не выявлен; ограничения сохранены | 22 |
| `calculate_mean_arterial_pressure` | [Приближенное среднее артериальное давление](../../src/clinical_rules/clinical/objective_data/calculate_mean_arterial_pressure/AUDIT.md) | Конкретный дефект не выявлен; ограничения сохранены | 27 |
| `calculate_urine_protein_creatinine_ratio` | [Белок/креатинин мочи](../../src/clinical_rules/clinical/objective_data/calculate_urine_protein_creatinine_ratio/AUDIT.md) | Конкретный дефект не выявлен; ограничения сохранены | 19 |
| `assess_hypertensive_warning` | [Предупреждающие признаки гипертензивного осложнения](../../src/clinical_rules/clinical/mixed/assess_hypertensive_warning/AUDIT.md) | Конкретный дефект не выявлен; ограничения сохранены | 3082 |
| `assess_ogtt_75g` | [Пороги 75-г ПГТТ WHO 2013 при беременности](../../src/clinical_rules/clinical/objective_data/assess_ogtt_75g/AUDIT.md) | Конкретный дефект не выявлен; ограничения сохранены | 90 |
| `assess_cervical_insufficiency_ru` | [Размерные критерии ИЦН РФ 2024](../../src/clinical_rules/clinical/mixed/assess_cervical_insufficiency_ru/AUDIT.md) | Конкретный дефект не выявлен; ограничения сохранены | 153 |
| `assess_suspected_preterm_labour_nice` | [NICE NG25: диагностическая ветвь при симптомах ПР](../../src/clinical_rules/clinical/mixed/assess_suspected_preterm_labour_nice/AUDIT.md) | D15 | 780 |
| `assess_fetal_growth_ru` | [Отдельные критерии ЗРП РФ 2025](../../src/clinical_rules/clinical/mixed/assess_fetal_growth_ru/AUDIT.md) | Конкретный дефект не выявлен; ограничения сохранены | 333 |
| `calculate_cerebroplacental_ratio` | [Цереброплацентарное отношение](../../src/clinical_rules/clinical/objective_data/calculate_cerebroplacental_ratio/AUDIT.md) | Конкретный дефект не выявлен; ограничения сохранены | 19 |
| `classify_intrapartum_ctg` | [NICE NG229: объединение экспертных категорий КТГ](../../src/clinical_rules/clinical/objective_data/classify_intrapartum_ctg/AUDIT.md) | D14 | 60 |
| `calculate_obstetric_shock_index` | [Акушерский шоковый индекс](../../src/clinical_rules/clinical/objective_data/calculate_obstetric_shock_index/AUDIT.md) | Конкретный дефект не выявлен; ограничения сохранены | 11 |
| `assess_postpartum_haemorrhage` | [Пороговые признаки послеродового кровотечения WHO / РФ 2025](../../src/clinical_rules/clinical/mixed/assess_postpartum_haemorrhage/AUDIT.md) | Конкретный дефект не выявлен; ограничения сохранены | 1744 |
| `assess_pregnancy_anaemia_who` | [Анемия при беременности: WHO 2024](../../src/clinical_rules/clinical/objective_data/assess_pregnancy_anaemia_who/AUDIT.md) | Конкретный дефект не выявлен; ограничения сохранены | 713 |
| `classify_confirmed_icp_rcog` | [Тяжесть подтвержденного холестаза беременности](../../src/clinical_rules/clinical/objective_data/classify_confirmed_icp_rcog/AUDIT.md) | Конкретный дефект не выявлен; ограничения сохранены | 24 |
| `classify_pop_q` | [Стадия POP-Q](../../src/clinical_rules/clinical/objective_data/classify_pop_q/AUDIT.md) | D10 | 45 |
| `describe_tanner_breast_stage` | [Стадия молочных желез Tanner B1–B5](../../src/clinical_rules/clinical/objective_data/describe_tanner_breast_stage/AUDIT.md) | Конкретный дефект не выявлен; ограничения сохранены | 11 |
| `describe_figo_fibroid_type` | [FIGO: локализация миоматозного узла](../../src/clinical_rules/clinical/objective_data/describe_figo_fibroid_type/AUDIT.md) | Конкретный дефект не выявлен; ограничения сохранены | 11 |
| `assess_musa_features` | [MUSA 2022: признаки аденомиоза](../../src/clinical_rules/clinical/objective_data/assess_musa_features/AUDIT.md) | D02 | 19690 |
| `classify_ifcpc_transformation_zone` | [IFCPC: тип зоны трансформации](../../src/clinical_rules/clinical/objective_data/classify_ifcpc_transformation_zone/AUDIT.md) | Конкретный дефект не выявлен; ограничения сохранены | 11 |
| `assess_preeclampsia_history` | [Анамнестический порог NICE для обсуждения профилактики ПЭ](../../src/clinical_rules/clinical/mixed/assess_preeclampsia_history/AUDIT.md) | Конкретный дефект не выявлен; ограничения сохранены | 4104 |
| `assess_vte_risk` | [Акушерская оценка ВТЭО РФ 2025 / RCOG 2026](../../src/clinical_rules/clinical/mixed/assess_vte_risk/AUDIT.md) | Конкретный дефект не выявлен; ограничения сохранены | 114 |

## Что ещё ограничивает применение

- Требуется независимое врачебное рецензирование клинической реализации.
- Краткие русские подписи анкет не заменяют проверенную языковую версию.
- POP-Q: спорные входы C/D требуют ручного стадирования до экспертного закрепления протокола.
- Wong–Baker: нужен оригинальный материал правообладателя.
- Принадлежность к выбранной редакции российских КР не доказывает актуальность её статуса в государственном реестре на любую будущую дату.

`urgent=False` интерпретируется только внутри конкретного применимого правила и не является общим исключением срочности. `not_applicable`, `insufficient_data` и требования коррекции измерения не являются отрицательным диагнозом. Проценты индивидуального риска и автоматическое лечение не добавлялись.

Актуальность государственного статуса всех российских PDF на любую будущую дату этим аудитом не подтверждается. Папка РФ указывает документированную связь с конкретной изученной редакцией. «Нормальная беременность» сохраняет год 2023 и просроченный плановый пересмотр; она не переименована в редакцию 2026.

Прямая повторная загрузка COPE вернула HTTP 403; первичная страница доступна через веб-просмотр/поиск, полной локальной копии нет. Это ограничение явно сохранено, а не замаскировано фиктивным скачиванием.

## Передача

Обновлённый [архив](../../output/clinical_rules_reviewed_2026-11-03.zip) содержит 40 комплектов, индивидуальные аудиты, остальные формы, первоисточники, 715 тестов медицинского набора и инструменты повторной проверки. Остальные 127 тестов относятся к полному рабочему проекту и в медицинский архив не включаются. Общие модули нужны пакету целиком.
