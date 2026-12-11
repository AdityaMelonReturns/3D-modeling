"""Read the SAM3 results cached by segment_sam3.py.

masks/<pid>/<image>.json   counts, boxes, scores, areas per concept (fast)
masks/<pid>/<image>.npz    the packed instance masks (loaded only when needed)
"""
import json
import os

import numpy as np


class ImageMasks:
    def __init__(self, base_path):
        self.base = base_path
        self.meta = json.load(open(base_path + ".json"))
        self.h, self.w = self.meta["shape"]
        self._npz = None

    @staticmethod
    def exists(base_path):
        return os.path.exists(base_path + ".json") and os.path.exists(base_path + ".npz")

    def instances(self, concept, min_score=0.0):
        """List of dict(box, score, area, index) for one text concept."""
        c = self.meta["concepts"].get(concept)
        if not c:
            return []
        return [dict(box=b, score=s, area=a, index=i)
                for i, (b, s, a) in enumerate(zip(c["boxes"], c["scores"], c["areas"])) if s >= min_score]

    def mask(self, concept, index):
        if self._npz is None:
            self._npz = np.load(self.base + ".npz")
        key = self.meta["concepts"][concept]["key"]
        packed = self._npz[key + "_masks"][index]
        return np.unpackbits(packed, axis=-1, count=self.w).astype(bool)

    def union(self, concept, min_score=0.5):
        m = np.zeros((self.h, self.w), bool)
        for inst in self.instances(concept, min_score):
            m |= self.mask(concept, inst["index"])
        return m
