import json
import os
import tempfile
import unittest

from warmctl_vllm.worker import Extension


class Rank(Extension):
    def __init__(self, rank):
        self.rank = rank

    def _warmctl_rank(self):
        return self.rank

    def checkpoint_prepare(self):
        return None

    def echo(self, value):
        return {'rank': self.rank, 'value': value}


class ReplyTest(unittest.TestCase):
    def test_every_rank_publishes_its_result(self):
        with tempfile.TemporaryDirectory() as root:
            reply = os.path.join(root, 'rpc', 'echo-1')
            for rank in range(3):
                self.assertEqual(Rank(rank).warmctl_rpc('echo', {'value': 7}, reply), {'rank': rank, 'value': 7})
            self.assertEqual(Rank(3).warmctl_rpc('checkpoint_prepare', {}, reply), None)
            self.assertEqual(sorted(os.listdir(reply)), ['0.json', '1.json', '2.json', '3.json'])
            self.assertEqual(os.stat(os.path.join(reply, '0.json')).st_mode & 0o777, 0o644)
            with open(os.path.join(reply, '2.json')) as stream:
                self.assertEqual(json.load(stream), {'result': {'rank': 2, 'value': 7}})
            with open(os.path.join(reply, '3.json')) as stream:
                self.assertEqual(json.load(stream), {'result': None})

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as reply:
            Rank(0).warmctl_rpc('echo', {'value': 1}, reply)
            with self.assertRaises(FileExistsError):
                Rank(0).warmctl_rpc('echo', {'value': 2}, reply)
            with self.assertRaises(ValueError):
                Rank(1).warmctl_rpc('_warmctl_rank', {}, reply)
            with self.assertRaises(ValueError):
                Rank(1).warmctl_rpc('echo', {'value': 1}, 'relative/dir')
            self.assertEqual(os.listdir(reply), ['0.json'])


if __name__ == '__main__':
    unittest.main()


class ReplicaTest(unittest.TestCase):
    def test_dense_replicas_use_the_index(self):
        from types import SimpleNamespace

        from warmctl_vllm.worker import replica
        # A dense model on vLLM with data_parallel_index: every replica has
        # data_parallel_rank 0.
        self.assertEqual(replica(SimpleNamespace(data_parallel_rank=0, data_parallel_index=5)), 5)
        # Expert parallelism keeps both equal.
        self.assertEqual(replica(SimpleNamespace(data_parallel_rank=3, data_parallel_index=3)), 3)
        # Older vLLM without the field.
        self.assertEqual(replica(SimpleNamespace(data_parallel_rank=2)), 2)


class SleepPrepareBackupTest(unittest.TestCase):
    def test_drops_weights_backups_and_keeps_other_tags(self):
        from types import SimpleNamespace

        released = []

        class FakeAllocator:
            def __init__(self):
                self.pointer_to_data = {
                    0x1000: SimpleNamespace(handle=(0, 4096), tag='weights', is_asleep=True, cpu_backup_tensor='w1'),
                    0x2000: SimpleNamespace(handle=(0, 8192), tag='weights', is_asleep=True, cpu_backup_tensor=None),
                    0x3000: SimpleNamespace(handle=(0, 2048), tag='runtime', is_asleep=True, cpu_backup_tensor='rt'),
                    0x4000: SimpleNamespace(handle=(0, 1024), tag='cudagraph', is_asleep=True, cpu_backup_tensor='cg'),
                }

            def _release_cpu_backup(self, backup):
                released.append(backup)

        alloc = FakeAllocator()

        class Worker(Extension):
            def _warmctl_rank(self):
                return 0

            def _warmctl_allocator(self):
                return alloc

            def _warmctl_collectives(self):
                return []

        res = Worker().warmctl_sleep_prepare()
        self.assertEqual(res['dropped_backup_bytes'], 4096)
        self.assertEqual(released, ['w1'])
        self.assertIsNone(alloc.pointer_to_data[0x1000].cpu_backup_tensor)
        self.assertEqual(alloc.pointer_to_data[0x3000].cpu_backup_tensor, 'rt')
        self.assertEqual(alloc.pointer_to_data[0x4000].cpu_backup_tensor, 'cg')

    def test_noop_without_backups_or_release_hook(self):
        from types import SimpleNamespace

        alloc = SimpleNamespace(pointer_to_data={
            0x1000: SimpleNamespace(handle=(0, 4096), tag='weights', is_asleep=True, cpu_backup_tensor=None),
        })

        class Worker(Extension):
            def _warmctl_rank(self):
                return 0

            def _warmctl_allocator(self):
                return alloc

            def _warmctl_collectives(self):
                return []

        res = Worker().warmctl_sleep_prepare()
        self.assertNotIn('dropped_backup_bytes', res)
