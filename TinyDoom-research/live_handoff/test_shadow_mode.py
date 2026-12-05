from threading import Event
import unittest

import numpy as np

from shadow_mode import ShadowObserver, infer


class ShadowModeTests(unittest.TestCase):
    def test_busy_worker_drops_new_proposals_and_old_focus_epoch_is_stale(self):
        done = Event()

        def slow_policy(_):
            if not done.wait(timeout=3):
                raise RuntimeError('Test did not release worker')
            return 1

        observer = ShadowObserver(slow_policy, period=0)
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        try:
            for tick in range(5):
                observer.observe(frame, (0, 0), tick)
            self.assertEqual(observer.counts['proposal_submitted'], 1)
            self.assertEqual(observer.counts['proposal_busy_skips'], 1)
            observer.observe(None, (0, 1), 5)
            self.assertEqual(len(observer.history), 0)
        finally:
            done.set()
            result = observer.close('test')
        self.assertEqual(result['counts']['proposal_completed'], 1)
        self.assertEqual(result['counts']['proposal_stale'], 1)

    def test_proposal_must_be_a_legal_action(self):
        for invalid in (None, -1, 3, True):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                infer(lambda _: invalid, None)


if __name__ == '__main__':
    unittest.main()
