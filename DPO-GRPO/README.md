# ДЗ 4. DPO и GRPO

Шамсутдинов Данис Маратович, М05-603.

Адаптеры: [DPO β=0,1](adapters/dpo/) и [GRPO](adapters/grpo/). В каталогах лежат веса PEFT и конфигурации. Веса базовой модели не входят в репозиторий.

[Отчёт](report.md) · [Таблица экспериментов](experiments.csv) · [График награды GRPO](reward_curve.png)

## Воспроизведение

Запускать из корня репозитория на одной CUDA GPU (исходный прогон — Colab T4). Для независимого воспроизведения использовать свежую рабочую копию без сохранённых `adapters/`, `runs/` и `test_answers_*.jsonl`: иначе сценарий пропускает готовые этапы. Исходники выгрузки при этом не трогать.

```bash
python -m pip install -r requirements.txt
python run_hw.py prepare
python test_cpu.py -v
python run_hw.py smoke
python collect_pairs.py
python train.py dpo
python train.py dpo_beta
python train.py grpo
python run_hw.py evaluate
```

Инференс одного адаптера без переобучения:

```bash
python run_hw.py prepare
python predict.py --adapter adapters/dpo --input data/test_inputs.jsonl --output replay_dpo_full.jsonl --batch-size 32
```

Для GRPO укажите `adapters/grpo`; для базы — `none`. `prepare` загружает данные курса и сверяет контрольные суммы. [Условие и официальный скорер](https://github.com/Dustin-RS/LLM_MIPT/tree/6bd8165e1b533c07225363bdc9271e70e660ed25/homeworks/hw04_dpo_grpo).

В репозитории сохранены три тестовых JSONL и результаты на dev. Структурная проверка прошла; у DPO число извлекается из 93,18% тестовых ответов при пороге оценки 95%. Метаданные абляции приложены, веса абляции не нужны для сдачи. Исходные данные, промежуточные чекпойнты и полные обучающие журналы не включены.
