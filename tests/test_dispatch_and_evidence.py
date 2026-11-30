"""Synthetic, standard-library-only checks; all writes stay in temporary folders."""
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def selected_function(path, name, namespace):
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


class ShipmentTests(unittest.TestCase):
    def check_ledger(self, count=1, start=2.5, end=None, shipped=None, batched=True, transform=None):
        end = start + .35 + .12 * min(count, 3) if end is None else end
        shipped = end if shipped is None else shipped
        jobs = [SimpleNamespace(release=0., times=(1., 0., 0.)) for _ in range(count)]
        events = []
        for j in range(count):
            events.extend([dict(time=0., kind='arrival', job=j),
                           dict(time=0., kind='place', job=j, dest=0)])
        for j in range(count):
            events.extend([dict(time=float(j), kind='start', job=j, machine=0),
                           dict(time=float(j+1), kind='finish', job=j, machine=0),
                           dict(time=float(j+1), kind='pack_ready' if batched else 'ship', job=j)])
        if batched:
            events.append(dict(time=start, kind='pack_start', orders=list(range(count)), end=end))
            events.extend(dict(time=shipped, kind='ship', job=j) for j in range(count))
        p = SimpleNamespace(events=events, scenario=SimpleNamespace(jobs=jobs), jobs=dict(enumerate(jobs)),
                            n=count, fail_quality=dict.fromkeys(range(count), False), material_on=False,
                            limited=False, batched=batched, yield_on=False, real_times=lambda j: (1., 0., 0.),
                            ship={j: shipped if batched else float(j+1) for j in range(count)})
        if transform:
            transform(p)
        check = selected_function(ROOT / 'src/shop_dispatch.py', 'check_shop',
                                  dict(Counter=Counter, INF=float('inf'), EPS=1e-8))
        return check(p)

    def test_valid_partial_full_and_unbatched(self):
        self.check_ledger()
        self.check_ledger(3, start=3.)
        self.check_ledger(batched=False)

    def test_reject_early_partial_batch(self):
        with self.assertRaises(AssertionError):
            self.check_ledger(start=1.)

    def test_reject_bad_duration(self):
        with self.assertRaises(AssertionError):
            self.check_ledger(end=2.5)

    def test_reject_early_shipment(self):
        with self.assertRaises(AssertionError):
            self.check_ledger(shipped=2.5)

    def test_reject_combined_zero_duration(self):
        with self.assertRaises(AssertionError):
            self.check_ledger(start=1., end=1., shipped=1.)

    def test_tolerance_boundaries(self):
        self.check_ledger(start=2.5-1e-8)
        self.check_ledger(shipped=2.97-.5e-8)
        self.check_ledger(end=2.97+.5e-8)
        with self.assertRaises(AssertionError):
            self.check_ledger(start=2.5-2e-8)
        with self.assertRaises(AssertionError):
            self.check_ledger(shipped=2.97-2e-8)

    def test_queue_order_and_duplicate_members(self):
        for orders in ([2, 1, 0], [0, 0, 1]):
            def transform(p):
                next(e for e in p.events if e['kind'] == 'pack_start')['orders'] = orders
            with self.assertRaises(AssertionError):
                self.check_ledger(3, start=3., transform=transform)

    def test_consecutive_batches(self):
        def transform(p):
            job = SimpleNamespace(release=0., times=(1., 0., 0.))
            p.scenario.jobs.append(job)
            p.jobs[3] = job
            p.n = 4
            p.fail_quality[3] = False
            p.ship[3] = 5.97
            p.events.extend([dict(time=0., kind='arrival', job=3),
                             dict(time=0., kind='place', job=3, dest=0),
                             dict(time=3., kind='start', job=3, machine=0),
                             dict(time=4., kind='finish', job=3, machine=0),
                             dict(time=4., kind='pack_ready', job=3),
                             dict(time=5.5, kind='pack_start', orders=[3], end=5.97),
                             dict(time=5.97, kind='ship', job=3)])
            p.events.sort(key=lambda e: e['time'])
        self.check_ledger(3, start=3., transform=transform)

    def test_rework(self):
        def transform(p):
            p.yield_on = p.fail_quality[0] = True
            p.jobs[1] = SimpleNamespace(times=(1., 0., 0.))
            p.events = [e for e in p.events if e['kind'] not in ('pack_ready', 'pack_start', 'ship')]
            p.events.extend([dict(time=1., kind='rework', job=1, parent=0),
                             dict(time=1., kind='place', job=1, dest=0),
                             dict(time=1., kind='start', job=1, machine=0),
                             dict(time=2., kind='finish', job=1, machine=0),
                             dict(time=2., kind='pack_ready', job=0),
                             dict(time=3.5, kind='pack_start', orders=[0], end=3.97),
                             dict(time=3.97, kind='ship', job=0)])
            p.ship[0] = 3.97
        self.check_ledger(transform=transform)


class LightweightTests(unittest.TestCase):
    def test_status_without_runtime(self):
        with tempfile.TemporaryDirectory() as runtime:
            result = subprocess.run([str(ROOT / 'g7.sh'), 'status'],
                                    env=dict(os.environ, G7_RUNTIME_ROOT=runtime),
                                    capture_output=True, text=True)
        self.assertIn(runtime, result.stdout)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('72', result.stdout)
        self.assertIn('unavailable', result.stdout.lower())


# Imports below are intentionally ordinary imports: these modules must stay lightweight.
from contextlib import ExitStack, redirect_stdout
import io
import gzip
import tempfile
from unittest.mock import patch
import evidence_io
import integrity
import worker_trial as trial


class EvidenceTests(unittest.TestCase):
    def test_failed_producer_publishes_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            historical = root / 'historical.json'
            historical.write_bytes(b'sentinel')
            commands = {'first.json': [sys.executable, '-B', '-c', 'print("complete")'],
                        'second.json': [sys.executable, '-B', '-c', 'print("partial"); raise SystemExit(1)']}
            with self.assertRaises(subprocess.CalledProcessError):
                evidence_io.run_receipts(commands, [root / 'new', root / 'mirror'])
            self.assertFalse((root / 'new').exists())
            self.assertFalse((root / 'mirror').exists())
            self.assertEqual(historical.read_bytes(), b'sentinel')

    def test_success_and_conflicting_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            commands = {'published.json': [sys.executable, '-B', '-c', 'print("complete")']}
            evidence_io.run_receipts(commands, [root / 'local', root / 'mirror'])
            for name in ('local', 'mirror'):
                self.assertEqual((root / name / 'published.json').read_bytes(), b'complete\n')
            with self.assertRaises(FileExistsError):
                evidence_io.run_receipts(commands, [root / 'other', root / 'mirror'])
            self.assertFalse((root / 'other').exists())
            self.assertEqual((root / 'mirror/published.json').read_bytes(), b'complete\n')

    def test_write_once_conflict_and_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'evidence.json'
            evidence_io.write_once(path, b'sentinel')
            evidence_io.write_once(path, b'sentinel')
            with self.assertRaises(RuntimeError):
                evidence_io.write_once(path, b'changed')
            alias = path.with_name('alias')
            alias.symlink_to(path)
            with self.assertRaises(RuntimeError):
                evidence_io.write_once(alias, b'sentinel')
            self.assertEqual(path.read_bytes(), b'sentinel')
            self.assertEqual(len(list(path.parent.iterdir())), 2)

    def test_diagnostic_refuses_existing_output_before_replay(self):
        main = selected_function(ROOT / 'shop_opportunity.py', 'main',
                                 dict(fresh_destinations=evidence_io.fresh_destinations))
        with tempfile.TemporaryDirectory() as directory:
            sentinel = Path(directory) / 'descriptive.json'
            sentinel.write_bytes(b'historical')
            with self.assertRaises(FileExistsError):
                main(Path(directory))
            self.assertEqual(sentinel.read_bytes(), b'historical')


class ManifestTests(unittest.TestCase):
    def test_current_manifest(self):
        self.assertGreater(integrity.verify_manifest(ROOT, ROOT / 'reference/source.sha256'), 14)

    def test_changed_missing_and_unsafe_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / 'file'
            target.write_bytes(b'valid')
            checksum = hashlib.sha256(b'valid').hexdigest()
            receipt = root / 'receipt'
            receipt.write_text(f'{checksum}  file\n')
            self.assertEqual(integrity.verify_manifest(root, receipt), 1)
            target.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                integrity.verify_manifest(root, receipt)
            target.unlink()
            with self.assertRaises(ValueError):
                integrity.verify_manifest(root, receipt)
            for name in ('../outside', '/tmp/outside', 'a/../file', './file', 'a//file', 'C:\\file', '.', ''):
                with self.subTest(name=name):
                    receipt.write_text(f'{checksum}  {name}\n')
                    with self.assertRaises(ValueError):
                        integrity.verify_manifest(root, receipt)
            target.symlink_to(ROOT / 'handoff.sha256')
            receipt.write_text(f'{integrity.HISTORICAL_RECEIPT}  file\n')
            with self.assertRaises(ValueError):
                integrity.verify_manifest(root, receipt)

    def test_historical_receipt_is_still_pinned(self):
        self.assertEqual(len(integrity.HISTORICAL_RECEIPT), 64)
        with self.assertRaises(ValueError):
            integrity.verify_historical(ROOT)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'baseline').mkdir()
            (root / 'file').write_bytes(b'original')
            receipt = f'{hashlib.sha256(b"original").hexdigest()}  file\n'.encode()
            (root / 'handoff.sha256').write_bytes(receipt)
            (root / 'baseline/pinned').write_bytes(b'baseline')
            with patch.object(integrity, 'HISTORICAL_RECEIPT', hashlib.sha256(receipt).hexdigest()), \
                 patch.object(integrity, 'BASELINE', {'pinned': hashlib.sha256(b'baseline').hexdigest()}):
                self.assertEqual(integrity.verify_historical(root), 1)
                (root / 'baseline/pinned').write_bytes(b'changed')
                with self.assertRaises(ValueError):
                    integrity.verify_historical(root)


class AttemptTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch("evidence_io.require_independent_volumes"))  # temp-dir fixture
        root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        (root / 'archive/baseline').mkdir(parents=True)
        (root / 'archive/baseline/G7_Reproduction_Kit_EN.zip').touch()
        values = dict(ARCHIVE=root / 'archive', RESULTS=root / 'local', MIRROR=root / 'mirror',
                      DESIGN=dict(trial.DESIGN, loads={'moderate': 880001}, pairs_per_load=2))
        for key, value in values.items():
            self.stack.enter_context(patch.object(trial, key, value))
        self.stack.enter_context(patch.object(trial, 'load_runtime'))
        self.stack.enter_context(patch.object(trial, 'provenance', return_value={'fixture': True}))
        self.stack.enter_context(patch.object(trial, 'warm', create=True))
        shop = SimpleNamespace(make=lambda *args: SimpleNamespace(export=lambda: {}), digest=lambda scene: 'fixture')
        self.stack.enter_context(patch.object(trial, 'shop', shop, create=True))
        self.stack.enter_context(redirect_stdout(io.StringIO()))
        self.stack.enter_context(patch.object(trial, 'summarize', side_effect=self.fake_summary))

    @staticmethod
    def fake_summary(records):
        if len(records) != 2:
            raise ValueError('Missing planned pairs')
        return dict(pairs=2, measured_paths=4, replay_verified_paths=4)

    @staticmethod
    def fake_episode(*args):
        return dict(calls=[], summary={'clear_loss': 123.})

    def run_success(self):
        with patch.object(trial, 'episode', side_effect=self.fake_episode):
            trial.run()

    def assert_retry(self, fail_at):
        calls = 0
        def episode(*args):
            nonlocal calls
            calls += 1
            if calls == fail_at:
                raise InterruptedError('fixture only')
            return self.fake_episode(*args)
        with patch.object(trial, 'episode', side_effect=episode):
            with self.assertRaises(InterruptedError):
                trial.run()
        before = trial.attempt_records()
        self.assertTrue(any(p.name.endswith('-measured.json') for p in before))
        self.assertEqual(trial.attempt_counts()['interrupted_attempts'], 1)
        self.run_success()
        after = trial.attempt_records()
        self.assertTrue(all(after[p] == data for p, data in before.items()))
        counts = trial.attempt_counts()
        self.assertEqual((counts['attempts'], counts['retries'], counts['completed_pairs']), (3, 1, 2))
        self.assertEqual(counts['interrupted_attempts'], 1)
        starts = [json.loads(data) for p, data in after.items() if p.name == 'start.json']
        self.assertTrue(any(s['retry_of'] == next(json.loads(v)['attempt_id'] for p, v in before.items()
                                                if p.name == 'start.json') for s in starts))
        with patch.object(trial, 'episode', side_effect=AssertionError('remeasured')):
            trial.run()
        self.assertEqual(trial.attempt_records(), after)

    def test_interrupt_after_first_arm(self):
        self.assert_retry(2)

    def test_interrupt_during_replay(self):
        self.assert_retry(3)

    def test_publication_failure_and_recovery(self):
        for location in ('local', 'mirror'):
            with self.subTest(location=location):
                # Each subcase uses fresh roots inside the enclosing temporary directory.
                with patch.object(trial, 'RESULTS', trial.RESULTS / location), \
                     patch.object(trial, 'MIRROR', trial.MIRROR / location):
                    trial.RESULTS.parent.mkdir(exist_ok=True)
                    trial.MIRROR.parent.mkdir(exist_ok=True)
                    original = trial.write_once
                    def fail_publication(path, content):
                        destination = trial.RESULTS if location == 'local' else trial.MIRROR
                        if path.parent == destination / 'pairs':
                            raise OSError('fixture publication failure')
                        original(path, content)
                    with patch.object(trial, 'write_once', side_effect=fail_publication), \
                         patch.object(trial, 'episode', side_effect=self.fake_episode):
                        with self.assertRaises(OSError):
                            trial.run()
                    self.assertEqual(trial.attempt_counts()['failed_attempts'], 1)
                    with patch.object(trial, 'episode', side_effect=self.fake_episode) as measured:
                        trial.run()
                    self.assertEqual(measured.call_count, 8 if location == 'local' else 4)
                    self.assertEqual(trial.attempt_counts()['retries'], 1 if location == 'local' else 0)
                    self.assertEqual(trial.attempt_counts()['completed_pairs'], 2)

    def test_unmatched_start_stays_unresolved_and_mirror_recovers_pair(self):
        load, seed, order = trial.schedule()[0]
        path = trial.MIRROR / 'attempts' / f'{load}_{seed}' / 'orphan' / 'start.json'
        trial.write_once(path, trial.json_bytes(dict(attempt_id='orphan', started_ns=0, retry_of=None,
                                                    load=load, seed=seed, order=list(order))))
        self.run_success()
        counts = trial.attempt_counts()
        self.assertEqual((counts['unresolved_attempts'], counts['retries']), (1, 1))
        local_pair = next((trial.RESULTS / 'pairs').glob('*.gz'))
        saved = local_pair.read_bytes()
        local_pair.unlink()
        with patch.object(trial, 'episode', side_effect=AssertionError('remeasured')):
            trial.run()
        self.assertEqual(local_pair.read_bytes(), saved)
        self.assertEqual(counts, trial.attempt_counts())

    def test_existing_checkpoint_and_summary_bytes_are_preserved(self):
        digest = hashlib.sha256(trial.json_bytes({'fixture': True})).hexdigest()
        originals = {}
        for load, seed, order in trial.schedule():
            pair = dict(load=load, seed=seed, order=list(order), protocol_sha256=digest,
                        replay_verified=True, arms={arm: self.fake_episode() for arm in trial.ARMS})
            path = trial.RESULTS / 'pairs' / f'{load}_{seed}.json.gz'
            originals[path] = gzip.compress(trial.json_bytes(pair), mtime=0)
        originals[trial.RESULTS / 'summary.json'] = trial.json_bytes(self.fake_summary([{}, {}]))
        for path, content in originals.items():
            trial.write_once(path, content)
        with patch.object(trial, 'episode', side_effect=AssertionError('remeasured')):
            trial.run()
        self.assertTrue(all(path.read_bytes() == content for path, content in originals.items()))
        self.assertEqual(trial.attempt_counts()['attempts'], 0)
        self.assertEqual(trial.attempt_counts()['completed_pairs'], 2)

    def test_pair_published_before_missing_terminal_is_not_remeasured(self):
        original = trial.write_once
        def fail_terminal(path, content):
            if path.name == 'terminal.json':
                raise OSError('fixture terminal failure')
            original(path, content)
        with patch.object(trial, 'write_once', side_effect=fail_terminal), \
             patch.object(trial, 'episode', side_effect=self.fake_episode):
            with self.assertRaises(OSError):
                trial.run()
        self.assertEqual(trial.attempt_counts()['unresolved_attempts'], 1)
        with patch.object(trial, 'episode', side_effect=self.fake_episode) as measured:
            trial.run()
        self.assertEqual(measured.call_count, 4)
        self.assertEqual(trial.attempt_counts()['unresolved_attempts'], 1)
        self.assertEqual(trial.attempt_counts()['retries'], 0)


class ScheduleTests(unittest.TestCase):
    def test_storage_failure_stops_before_warmup_or_measurement(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            local = root / 'local' / 'trial'
            local.parent.mkdir()
            stack.enter_context(patch.object(trial, 'load_runtime'))
            stack.enter_context(patch.object(trial, 'RESULTS', local))
            stack.enter_context(patch.object(trial, 'MIRROR', root / 'absent' / 'trial'))
            warm = stack.enter_context(patch.object(trial, 'warm', create=True))
            measure = stack.enter_context(patch.object(trial, 'fit_pair'))
            with self.assertRaisesRegex(RuntimeError, 'cannot publish'):
                trial.run()
            warm.assert_not_called()
            measure.assert_not_called()
            self.assertEqual(list(local.parent.iterdir()), [])

    def test_original_schedule_bytes_and_counts(self):
        cases = trial.schedule()
        self.assertEqual(hashlib.sha256(json.dumps(cases).encode()).hexdigest(),
                         'ac81318ee6b94fda665aed8d3e161e57492b9b427be7a4bf73c0b5c696d70503')
        self.assertEqual(len({seed for _, seed, _ in cases}), 72)
        for load in trial.DESIGN['loads']:
            self.assertEqual(Counter(order for name, _, order in cases if name == load),
                             {trial.ARMS: 12, trial.ARMS[::-1]: 12})

    def test_missing_pairs_prevent_estimation_without_numpy(self):
        with self.assertRaisesRegex(ValueError, 'All predeclared pairs'):
            trial.summarize([])

    def test_unavailable_run_and_full_verify_fail_clearly(self):
        with tempfile.TemporaryDirectory() as runtime:
            for command in ([sys.executable, '-B', 'src/worker_trial.py', 'run'], ['./g7.sh', 'verify']):
                result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                        env=dict(os.environ, G7_RUNTIME_ROOT=runtime))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('prerequisites unavailable', result.stderr)

    def test_output_probes_are_before_trial_and_reject_aliases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            local, mirror = root / 'local', root / 'mirror'
            local.mkdir()
            mirror.mkdir()
            env = dict(os.environ, G7_RESULTS_ROOT=str(local), G7_MIRROR_ROOT=str(mirror))
            def probe():
                return subprocess.run([str(ROOT / 'g7.sh'), 'storage-check'], env=env,
                                      capture_output=True, text=True)
            result = probe()
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('independent volumes', result.stderr)
            self.assertFalse(list(local.iterdir()) or list(mirror.iterdir()))
            alias = root / 'alias'
            alias.symlink_to(local)
            env['G7_MIRROR_ROOT'] = str(alias)
            self.assertNotEqual(probe().returncode, 0)
            self.assertFalse(list(local.iterdir()))


if __name__ == '__main__':
    unittest.main()
