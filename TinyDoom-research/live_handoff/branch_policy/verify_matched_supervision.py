"""Reconcile the frozen pilot and independently replay saved paired labels."""
from collections import Counter
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from pilot_matched_supervision import ARMS, OUT, hash_file, validate_saved


def main():
    freeze = json.loads((OUT/'freeze.json').read_text())
    result = json.loads((OUT/'pilot.json').read_text())
    episodes = result['episodes']
    decoded = [[e['fixture'][k] for k in ('seed','driver','planned_release_limit','idle_decisions')] + [e['age']]
               for e in episodes]
    assert decoded == freeze['training_schedule']
    assert not {r[0] for r in decoded} & {r[0] for r in freeze['reserved_development_schedule']}
    kept = [e for e in episodes if e['paired']]
    assert {p.name for p in (OUT/'pairs').iterdir()} == {Path(e['path']).name for e in kept}
    totals = Counter()
    for e in kept:
        file = OUT/e['path']
        assert hash_file(file) == e['sha256']
        with np.load(file, allow_pickle=False) as pairs:
            size = e['matched_labels']
            assert size == min(e['tails'][a]['available_labels'] for a in ARMS)
            np.testing.assert_array_equal(pairs['route_tic'], pairs['learner_tic'])
            for arm in ARMS:
                labels = pairs[f'{arm}_target']
                rgb = pairs[f'{arm}_rgb']
                assert labels.shape == (size,) and rgb.shape == (size,4,64,64,3) and rgb.dtype == np.uint8
                histogram = np.bincount(labels, minlength=3)
                np.testing.assert_array_equal(histogram, e['action_counts'][arm])
                totals.update({(arm, i):int(n) for i,n in enumerate(histogram)})
            assert e['different_anchor'] == (not np.array_equal(pairs['route_rgb'][0], pairs['learner_rgb'][0]))
    coverage = result['coverage'][0]
    assert len(kept) == coverage['pairs'] and sum(e['matched_labels'] for e in kept) == coverage['matched_labels_per_arm']
    assert all(coverage[f'{arm}_action_{i}'] == totals[arm,i] for arm in ARMS for i in range(3))
    original = Path.cwd()
    with tempfile.TemporaryDirectory(prefix='verify-matched-supervision-') as scratch:
        os.chdir(scratch)
        try:
            for driver in ('scripted','uniform'):
                e = next((e for e in kept if e['fixture']['driver']==driver), None)
                if e is None:
                    continue
                with np.load(OUT/e['path'], allow_pickle=False) as pairs:
                    for arm in ARMS:
                        validate_saved(e['fixture'], OUT/'fixtures', e['visits'][arm],
                                       *(pairs[f'{arm}_{key}'] for key in ('rgb','target','tic')))
                print(f"Seed {e['fixture']['seed']} ({driver}): both saved label sequences replay byte-exact.")
        finally:
            os.chdir(original)
    print(f"Verified {len(episodes)} scheduled starts, {len(kept)} paired archives and {coverage['matched_labels_per_arm']} ordered labels per arm.")


if __name__ == '__main__':
    main()
