"""Run HW4 stages from the project directory; keep that directory on Drive in Colab."""
import argparse
import subprocess
import sys
from pathlib import Path

from math_task import rows, write_jsonl
from prepare_data import prepare


def run(*args):
    subprocess.run([sys.executable, '-u', *map(str, args)], check=True)


def train(name, smoke):
    run('train.py', name, *(['--smoke'] if smoke else []))


def infer(name, source, output, stats=None, smoke=False):
    if Path(output).is_file() and (stats is None or Path(stats).is_file()):
        return
    adapter = 'none' if name == 'base' else Path('smoke' if smoke else '.') / 'adapters' / name
    run('predict.py', '--adapter', adapter, '--input', source, '--output', output,
        *(['--stats', stats] if stats else []))


def main(stage):
    prepare()
    if stage == 'prepare':
        return
    if stage == 'smoke':
        run('collect_pairs.py', '--smoke')
        source = Path('smoke/dev_inputs.jsonl')
        write_jsonl(source, rows('data/dev.jsonl')[:4])
        for name in ('dpo', 'dpo_beta', 'grpo'):
            train(name, True)
            infer(name, source, f'smoke/{name}.jsonl', smoke=True)
        return
    if stage in ('train', 'all'):
        run('collect_pairs.py')
        for name in ('dpo', 'dpo_beta', 'grpo'):
            train(name, False)
    if stage in ('evaluate', 'all'):
        from verify import replay_subset
        replay_input = 'runs/replay_inputs.jsonl'
        write_jsonl(replay_input, replay_subset(rows('data/test_inputs.jsonl')))
        for name in ('base', 'dpo', 'dpo_beta', 'grpo'):
            folder = f'runs/{name}'
            infer(name, 'data/dev.jsonl', f'{folder}/dev.jsonl', f'{folder}/dev_stats.json')
            if name != 'dpo_beta':
                infer(name, 'data/test_inputs.jsonl', f'test_answers_{name}.jsonl', f'{folder}/test_stats.json')
            if name in ('dpo', 'grpo'):
                infer(name, replay_input, f'{folder}/replay.jsonl')
        run('evaluate.py')
        run('plot_reward.py')
        run('verify.py', '--training', '--replay')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'smoke', 'train', 'evaluate', 'all'))
    main(parser.parse_args().stage)
