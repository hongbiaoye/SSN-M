"""Exclusive, complete voxel partitions for Region-aware Tokenizer v6.

Primary key: NSD `streams_raw` (−1..7). This labels every nsdgeneral voxel
(15724/15724). We do NOT use prf-visualrois alone (∼70% Unassigned).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

MAPPING_CSV = Path(
    '/data/USER/YHB2026/NSD_VINDEX/evidence_spike_refine/nsd_voxel_audit/voxel_mapping_S1.csv'
)


def load_stream_partition(xyz: np.ndarray | None = None, mapping_csv: Path = MAPPING_CSV):
    """Return exclusive region id per voxel and region metadata.

    region_ids[i] ∈ {0..R-1}, every voxel assigned exactly once.
    Region order follows sorted unique streams_raw values.
    """
    import pandas as pd

    df = pd.read_csv(mapping_csv)
    n = len(df)
    if xyz is not None and len(xyz) != n:
        raise ValueError(f'xyz length {len(xyz)} != mapping {n}')
    if xyz is not None:
        map_xyz = df[['x_mm', 'y_mm', 'z_mm']].to_numpy(dtype=np.float64)
        if np.abs(map_xyz - np.asarray(xyz, dtype=np.float64)).max() > 1e-3:
            raise ValueError('mapping XYZ does not match geometry')

    raw = df['streams_raw'].to_numpy(dtype=np.int64)
    stream_name = df['stream_roi'].astype(str).to_numpy()
    labels = np.sort(np.unique(raw))
    # map raw -> 0..R-1
    remap = {int(v): i for i, v in enumerate(labels)}
    region_ids = np.asarray([remap[int(v)] for v in raw], dtype=np.int64)

    # human-readable name: majority stream_roi string within each raw bin
    names = []
    for v in labels:
        mask = raw == v
        vals, counts = np.unique(stream_name[mask], return_counts=True)
        names.append(str(vals[counts.argmax()]))

    meta = {
        'scheme': 'streams_raw_exclusive',
        'n_voxels': int(n),
        'n_regions': int(len(labels)),
        'streams_raw_values': labels.tolist(),
        'region_names': names,
        'counts': [int((region_ids == i).sum()) for i in range(len(labels))],
        'unassigned_stream_roi_string': int((stream_name == 'Unassigned').sum()),
        'note': 'Complete partition via streams_raw; prf-visualrois not used as sole key',
    }
    # sanity: exclusive + complete
    if region_ids.min() < 0 or region_ids.max() >= len(labels):
        raise RuntimeError('region id out of range')
    if sum(meta['counts']) != n:
        raise RuntimeError('voxel count mismatch')
    return region_ids, meta


def region_index_lists(region_ids: np.ndarray) -> list[np.ndarray]:
    """List of voxel index arrays, one per region (sorted)."""
    r = int(region_ids.max()) + 1
    return [np.flatnonzero(region_ids == i).astype(np.int64) for i in range(r)]
