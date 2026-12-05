"""Worker failure paths must release processes and report the original error."""
import io
import json
import queue
import unittest
from unittest.mock import MagicMock, patch

from gi_methods import evaluation, worker
from gi_methods.solvers import Result


class WorkerLifecycle(unittest.TestCase):
    def test_failed_startup_reaps_process_and_closes_pipes(self):
        for failure in ('timeout', 'broken_pipe', 'broken_pipe_close', 'not_ready'):
            with self.subTest(failure=failure):
                solver = evaluation.IsolatedSolver('spectral')
                process, messages = MagicMock(), MagicMock()
                if failure == 'timeout':
                    messages.get.side_effect = queue.Empty
                    expected = queue.Empty
                elif failure in ('broken_pipe', 'broken_pipe_close'):
                    process.stdin.flush.side_effect = BrokenPipeError('worker exited')
                    if failure == 'broken_pipe_close':
                        process.stdin.close.side_effect = BrokenPipeError('worker exited')
                    expected = BrokenPipeError
                else:
                    messages.get.return_value = {'error': 'startup failed'}
                    expected = RuntimeError
                with patch.object(evaluation.subprocess, 'Popen', return_value=process), \
                        patch.object(evaluation.threading, 'Thread'), \
                        patch.object(evaluation.queue, 'Queue', return_value=messages):
                    with self.assertRaises(expected):
                        solver._start()
                process.kill.assert_called_once_with()
                process.wait.assert_called_once_with(timeout=5.)
                process.stdin.close.assert_called_once_with()
                process.stdout.close.assert_called_once_with()
                self.assertIsNone(solver.process)

    def test_malformed_first_request_reports_error_and_worker_can_continue(self):
        config = dict(method='spectral', checkpoint=None, device='cpu')
        valid = dict(A=[[0, 1], [1, 0]], B=[[0, 1], [1, 0]], T0=None)
        stream = io.StringIO(json.dumps(config) + '\n{invalid\n' + json.dumps(valid) + '\n')
        solver = MagicMock()
        solver.solve.return_value = Result(None, 'UNKNOWN', .01)
        messages = []
        with patch.object(worker.sys, 'stdin', stream), \
                patch.object(worker, 'Solver', return_value=solver), \
                patch.object(worker, 'send', side_effect=messages.append), \
                patch.object(worker.time, 'perf_counter', side_effect=[100., 100.25, 101., 101.1]):
            worker.main()
        self.assertEqual(messages[0], {'ready': True})
        self.assertTrue(messages[1]['error'].startswith('JSONDecodeError:'))
        self.assertEqual(messages[1]['seconds'], .25)
        self.assertEqual(messages[2], {'started': True})
        self.assertEqual(messages[3]['status'], 'UNKNOWN')
        solver.solve.assert_called_once()


if __name__ == '__main__':
    unittest.main()
