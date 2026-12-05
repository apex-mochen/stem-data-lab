# Optical flow through sparse video metadata

This replay uses two repository MP4s and one repository JPEG. Three inputs
cover missing metadata, mixed null and existing metadata, and frame-field
input. The latter two start with an empty media row. The scorer uses OpenCV
Farneback at a configured size of 24 × 24 and exports typed Parquet.

Data-Juicer main `66797fa` rejected missing metadata before export in the
standalone, Ray task, and Ray actor modes. Candidate `c8da45c` completed all
nine combinations, with 24 exported rows across the three modes. Comparing
by input ID, every mode preserved the existing source field and produced
matching optical-flow digests and scores at nine decimal places. Duplicate
videos preserved both entries, one-frame input preserved the empty flow for
that video, and empty media rows had an empty flow list.

The separate main control supplies metadata to six nonempty rows. The control
and candidate match in shape, score at nine decimals, and frame-pair count.
The maximum absolute component difference was approximately 5 × 10⁻¹¹.
Main used JSON-encoded metadata in two of the controls, with rounded numeric
values. The candidate exported typed float64 lists for those same inputs.

Run from a Data-Juicer checkout in an environment with Python 3.12.14,
OpenCV 4.10.0, Datasets 4.8.4, PyArrow 26.0.1, and Ray 2.52.0. Use the
repository's `tests/ops/data` directory as `MEDIA` and fresh output paths.
The script uses a disposable local three-CPU Ray cluster for task and actor.

```bash
PYTHONPATH="$BASE" python replay.py "$MEDIA" baseline --runners default task actor --cases missing --expect-failure
PYTHONPATH="$CANDIDATE" python replay.py "$MEDIA" candidate --runners default task actor
PYTHONPATH="$BASE" python replay.py "$MEDIA" control --runners default --control
python compare.py baseline candidate control verified.json
```

[Verified receipts](verified.json)
