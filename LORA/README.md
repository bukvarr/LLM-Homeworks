# ДЗ 3. LoRA для вызова инструментов

Шамсутдинов Данис Маратович, М05-603.

[Финальный адаптер LoRA](results/final_adapter/) · [Отчёт](report.md) · [Таблица экспериментов](experiments.csv)

В каталоге адаптера лежат веса PEFT и конфигурация. Для сдачи по условию курса прикрепите эти два файла к релизу репозитория или загрузите их на Hugging Face Hub и добавьте публичную ссылку сюда. Веса базовой модели в репозиторий не входят.

## Воспроизведение

Запускать из корня репозитория на одной CUDA GPU. Исходный прогон выполнен в Colab на Tesla T4. Возьмите `train.jsonl`, `dev.jsonl` и `test_inputs.jsonl` из [каталога задания](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw03_lora_tools/data) и положите их в `data/`.

```bash
python -m pip install -r requirements.txt
python run_hw.py
```

Сценарий считает zero-shot и three-shot, сравнивает четыре адаптера и обучает победителя на полном train. Для независимого прогона используйте рабочую копию без `results/`, `experiments.csv` и `test_answers*.jsonl`: сценарий пропускает уже сохранённые этапы. Итоговую конфигурацию можно обучить отдельно:

```bash
python train.py --variant lora16_all --output results/retrained_adapter
```

Инференс с сохранённым адаптером и без него:

```bash
python predict.py --adapter results/final_adapter --input data/test_inputs.jsonl --output replay_adapter.jsonl
python predict.py --adapter none --input data/test_inputs.jsonl --output replay_base.jsonl
```

Генерация жадная. Поле `calls` содержит список вызовов, `[]` при отсутствии подходящего инструмента или `null`, если ответ не удалось разобрать. Тестовые эталоны закрыты; точность в отчёте относится к dev.
