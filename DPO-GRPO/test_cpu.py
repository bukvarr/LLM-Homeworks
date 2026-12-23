"""Checks that do not import the downloaded scorer or require ML packages."""
import tempfile
import unittest
from pathlib import Path

from math_task import DEMO_IDS, TASKS, atomic_open, rows, training_rows, write_jsonl
from prepare_data import BLOBS, blob_id


class DataTests(unittest.TestCase):
    def test_official_splits(self):
        for path, sha in BLOBS.items():
            self.assertEqual(blob_id(Path(path).read_bytes()), sha)
        counts = {'train': 7173, 'dev': 300, 'test_inputs': 1319}
        splits = {name: rows(f'data/{name}.jsonl') for name in counts}
        self.assertEqual({name: len(data) for name, data in splits.items()}, counts)
        self.assertTrue(all('answer' not in row for row in splits['test_inputs']))
        from unittest.mock import patch
        with patch('math_task.TRAIN', Path('data/train.jsonl')):
            expected = training_rows()
            self.assertEqual(len(expected), TASKS)
            self.assertEqual(expected, training_rows())
        self.assertFalse(DEMO_IDS & {r['id'] for r in expected})
        held_out = {r['question'] for name in ('dev', 'test_inputs') for r in splits[name]}
        used = expected + [r for r in splits['train'] if r['id'] in DEMO_IDS]
        self.assertFalse({r['question'] for r in used} & held_out)

    def test_interruption_preserves_checkpoint(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'reward.jsonl'
            write_jsonl(path, [{'step': 1, 'reward': 0.25}])
            with self.assertRaises(RuntimeError):
                with atomic_open(path) as f:
                    f.write('{"step":')
                    raise RuntimeError('interrupted')
            self.assertEqual(rows(path, key='step'), [{'step': 1, 'reward': 0.25}])
            self.assertEqual(list(Path(root).iterdir()), [path])
            write_jsonl(path, [{'step': 1}, {'step': 1}])
            with self.assertRaises(ValueError):
                rows(path, key='step')


if __name__ == '__main__':
    unittest.main()
