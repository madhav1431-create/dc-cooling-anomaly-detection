"""Export a trusted, in-memory sklearn forest to numeric arrays for inference."""

import json
from pathlib import Path

import numpy as np


def pack(forest, reference):
    if list(forest.classes_) != list(range(5)):
        raise ValueError("Expected the five FrostByte classes in code order")
    trees = [est.tree_ for est in forest.estimators_]
    roots = np.cumsum([0] + [t.node_count for t in trees[:-1]], dtype=np.int32)

    def children(side):
        links = []
        for start, tree in zip(roots, trees, strict=True):
            child = getattr(tree, side)
            links.append(np.where(child < 0, -1, start + child))
        return np.concatenate(links).astype(np.int32)

    values = np.concatenate([t.value[:, 0, :] for t in trees])
    if not np.allclose(values.sum(1), 1):
        raise ValueError("Use scikit-learn with normalized tree values")
    # Only leaves contribute class probabilities.
    feature = np.concatenate([t.feature for t in trees]).astype(np.int8)
    values[feature >= 0] = 0
    return dict(
        roots=roots,
        feature=feature,
        left=children("children_left"),
        right=children("children_right"),
        proba=values,
        threshold=np.concatenate([t.threshold for t in trees]),
        median=reference[0],
        scale=reference[1],
    )


def save(directory, arrays, settings):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(path / "forest.npz", **arrays)
    config = json.dumps(
        settings, indent=2, sort_keys=True, allow_nan=False, default=lambda x: x.tolist()
    )
    (path / "settings.json").write_text(config + "\n", encoding="utf8", newline="\n")
