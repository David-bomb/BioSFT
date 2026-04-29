# BioSFT — QLoRA SFT + DPO для Qwen3-4B на BioInstruct

> **Почему всё в Jupyter-блокнотах?**
> Проект разрабатывался и запускался на **Kaggle**, где доступна только нотбук-среда. Поэтому весь pipeline (обучение, eval, генерация preference-данных) находится внутри трёх блокнотов. Тренировочные `.py`-модули материализуются прямо из ячеек через `%%writefile /kaggle/working/src/...`, а DDP-запуск делается через `!torchrun ...` тоже из ячейки.
>
> **Почему fp16, а не bf16?**
> Бесплатный Kaggle даёт 2× **Tesla T4** (Turing, sm_75). T4 **не поддерживает bf16** аппаратно, поэтому всё считается в **fp16 + GradScaler**. Из той же причины вместо attention-оптимизаций уровня FlashAttention-2 используется обычный SDPA, а модель грузится в **NF4 4-bit (bitsandbytes)** — иначе 4B параметров + reference-модель для DPO в 16 ГБ VRAM не влезают.

---

## Задача

Дообучить открытую модель **Qwen3-4B-Instruct-2507** на биомедицинском instruction-датасете **BioInstruct** (~25k пар instruction/input/output) так, чтобы:

1. Поднять качество на профильных биомед-бенчмарках (PubMedQA как primary metric).
2. Не «сломать» модель на общих знаниях — MMLU выступает в роли guard-метрики против catastrophic forgetting.
3. Сделать это в условиях бюджетной железяки (2× T4, 16 ГБ × 2) — то есть с QLoRA, gradient checkpointing, accumulation и без bf16/FlashAttention.

Дополнительно — попрактиковаться в полном RLHF-light цикле: после SFT собрать preference-данные через LLM-as-Judge и докрутить модель через **DPO**.

## Способ решения

Трёхступенчатый pipeline, каждый этап = отдельный блокнот, каждый блокнот выгружает свой Kaggle Dataset, который подхватывается следующим:

```
BioInstruct ─► [01 EDA + Baseline] ─► bioinstruct-prepared ─►
                                                            │
                                                            ▼
                                              [02 QLoRA SFT + Eval] ─► sft-checkpoint ─►
                                                                                       │
                                                                                       ▼
                                                                      [03 DPO + Eval] ─► dpo-checkpoint
```

### Этап 1 — `1-bioinstruct-eda.ipynb`

- EDA по BioInstruct: распределение типов задач (по первым 3 словам instruction), длины в токенах, поиск проблем (пустые output'ы, дубликаты, выбросы).
- Очистка: выкидываются пустые ответы, дубликаты по хэшу `(instruction+input+output)` и примеры длиннее `MAX_SEQ_LENGTH=1024` (таких всего 3 из 25005).
- **Train/Val split 85/15** со стратификацией по `task_type` (top-10 типов + `other`), сид 42.
- **Baseline-eval** базовой Qwen3-4B-Instruct (NF4) на:
  - **PubMedQA** (`pqa_labeled`, 1000 примеров) — 0-shot и 1-shot (среднее по 3 запускам с разными few-shot-сэмплами, исключая `maybe`).
  - **MMLU** — 4 категории как guard-метрика (`abstract_algebra`, `computer_security`, `high_school_us_history`, `conceptual_physics`).
  - 200 open-ended генераций из val для последующего offline-сравнения.
- Артефакты: `prepared_data/{train,val}.jsonl`, `results/baseline/{metrics.json, *_preds.jsonl, generations.jsonl}`.

### Этап 2 — `2-bioinstruct-sft.ipynb`

QLoRA SFT с DDP на двух T4.

**Конфигурация LoRA:**
- `r=16`, `α=32`, `dropout=0.05`
- Target modules: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` (все linear-слои attention + MLP)
- Base в NF4, compute dtype fp16, double quantization

**Тренировка:**
- Кастомный `SFTDataset`: использует `tokenizer.apply_chat_template`, **маскирует loss на user-части** (`labels[:user_len] = -100`), кастомный коллатор паддит `input_ids` до `pad_token_id`, `labels` до `-100`.
- Оптимизатор `bnb.optim.PagedAdamW8bit`, lr=2e-4, weight_decay=0.01.
- Mixed precision: `autocast(dtype=fp16)` + `GradScaler` (потому что bf16 нет).
- Manual gradient accumulation (8 шагов), `clip_grad_norm_=0.3` после `unscale_`.
- Schedule: `LinearLR` warmup (5%) → `CosineAnnealingLR`, склеены через `SequentialLR`.
- Per-device batch=2, accumulation=8 → effective batch=32 на 2 GPU.
- Сохраняется только LoRA-адаптер каждые 100 optim-steps + финал.

**Eval после SFT** — тот же набор (PubMedQA 0-shot/1-shot, MMLU, 200 open-ended).

Полученные дельты:

| Метрика              | Base   | SFT    | Δ      |
|----------------------|--------|--------|--------|
| PubMedQA 0-shot      | 54.4%  | 65.8%  | +11.4% |
| PubMedQA 1-shot      | 61.4%  | 70.1%  | +8.7%  |
| MMLU avg (guard)     | 72.6%  | 74.6%  | +2.0%  |

### Этап 3 — `3-bioinstruct-dpo.ipynb`

Полный preference pipeline с нуля (без библиотеки `trl`):

**3.1 Сбор preference-данных:**
- Берём 500 промптов из train, **батчевая** генерация по 4 ответа на промпт SFT-моделью (`temperature=0.7`, left-padding для batched generation).
- **LLM-as-Judge через OpenRouter**: каждый ответ оценивается моделью `qwen/qwen3.5-flash-02-23` по трём критериям (`correctness`, `completeness`, `safety`, шкала 1–5), формат ответа — JSON. Параллелизм через `ThreadPoolExecutor` (20 воркеров) с retry + exponential backoff.
- Из 4 ответов на промпт берём `chosen=argmax(total)`, `rejected=argmin(total)`. Пары с малой разницей или <2 валидных скоров отбрасываются.

**3.2 DPO-обучение:**
- Реализован **руками**, без `trl.DPOTrainer`. В одном GPU-процессе живут **policy и reference-модель одновременно** — обе грузятся в NF4, обе с одним и тем же SFT-адаптером:
  - policy: `PeftModel.from_pretrained(..., is_trainable=True)` — обучаемая.
  - reference: тот же адаптер, `eval()` + `requires_grad=False`.
- `compute_log_probs` — стандартный shift `logits[:, :-1]` против `labels[:, 1:]` с маской `-100`, sum по последовательности.
- `dpo_loss = -logsigmoid(β · ((π_c − π_r) − (ref_c − ref_r))).mean()`, β=0.1.
- Дополнительно логируются `chosen_reward`, `rejected_reward` и `preference_accuracy = (chosen_reward > rejected_reward).mean()`.
- lr=5e-5 (ниже SFT), 1 эпоха, per-device batch=1, accumulation=16 — DPO нужно держать **2 forward-prохода × 2 модели** в памяти, любой больший батч не влезает в 16 ГБ.

**3.3 Eval:** тот же набор (PubMedQA, MMLU, 200 open-ended) для сравнительной таблицы Base vs SFT vs DPO.

## Технические ограничения и почему они так влияют на код

| Ограничение                                                  | Следствие                                                                                                                                                                  |
|--------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Kaggle = только Jupyter, не CLI                              | Весь код в `.ipynb`. Источники тренировки записываются на диск через `%%writefile`. DDP запускается через `!torchrun ...` из shell-ячейки.                                 |
| **T4 не поддерживает bf16**                                  | Mixed precision только через **fp16 + GradScaler**. `unscale_` обязателен перед `clip_grad_norm_`, иначе клип неправильный. bf16 убрал бы overflow-проблемы — но недоступно.|
| 16 GB VRAM × 2                                               | NF4 4-bit квантизация base-модели обязательна. Gradient checkpointing (`use_reentrant=False`). PagedAdamW8bit. Для DPO — `per_device_batch=1` + accumulation=16.            |
| Sm_75 (Turing)                                               | Нет FlashAttention-2 — обычный SDPA. Меньше скорость, но корректность не страдает.                                                                                          |
| Отсутствие постоянного хранилища                             | Артефакты между этапами передаются как **Kaggle Datasets** — отсюда жёстко прописанные пути `/kaggle/input/datasets/kotshubin/...` и `/kaggle/working/...`.                |
| Сессия Kaggle ограничена по времени                          | DPO считается на 500 парах, а не на нескольких тысячах. SFT — 1–2 эпохи, не больше.                                                                                         |
| `bigbio/med_qa` сломан в новых версиях `datasets`            | MedQA-eval **закомментирован** — у датасета `loading script`, а `trust_remote_code` больше не поддерживается.                                                              |

## Структура репозитория

```
.
├── 1-bioinstruct-eda.ipynb     # EDA + split + baseline eval
├── 2-bioinstruct-sft.ipynb     # QLoRA SFT + eval
├── 3-bioinstruct-dpo.ipynb     # Preference data + DPO + eval
└── README.md
```

В репозитории **нет** `.py`-файлов: вся train-логика (`data.py`, `utils.py`, `train_sft.py`, `data_dpo.py`, `utils_dpo.py`, `train_dpo.py`) генерируется ячейками `%%writefile` в момент запуска блокнота.

## Воспроизведение

1. На Kaggle создаётся private notebook, копируется содержимое `1-bioinstruct-eda.ipynb`. В Secrets кладётся `HF_token_super`. Включается accelerator **GPU T4 ×2**.
2. После прогона — Save Version → создать Kaggle Dataset из `working/` под именем `bioinstruct-prepared`.
3. Аналогично для `2-bioinstruct-sft.ipynb` (на входе подключаем `bioinstruct-prepared`, на выходе создаём `sft-checkpoint`).
4. Для блокнота 3 дополнительно нужен Secret `OpenRouter_Token` (для LLM-as-Judge). На входе подключаются оба прошлых датасета.

Сиды зафиксированы (`SEED=42`), но генерация в eval-фазе сэмплирующая (`do_sample=True, temperature=0.1`) — небольшой шум run-to-run ожидаем.
