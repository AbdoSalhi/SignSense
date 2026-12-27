"""Greedy IoU matching with one-to-one assignments and per-track probability EMA."""
from .common import iou


class Tracker:
    def __init__(self, alpha=.6, threshold=.3, max_age=8):
        self.alpha, self.threshold, self.max_age = alpha, threshold, max_age
        self.tracks, self.next_id = {}, 1

    def update(self, observations):
        for t in self.tracks.values():
            t["age"] += 1
        candidates = sorted([(iou(t["box"], o["box"]), tid, j)
                             for tid, t in self.tracks.items() for j, o in enumerate(observations)], reverse=True)
        used_t, used_o, matches = set(), set(), {}
        for overlap, tid, j in candidates:
            if overlap >= self.threshold and tid not in used_t and j not in used_o:
                used_t.add(tid); used_o.add(j); matches[j] = tid
        for j, obs in enumerate(observations):
            tid = matches.get(j)
            if tid is None:
                tid = self.next_id
                self.next_id += 1
                probs = list(obs["probabilities"])
            else:
                probs = [self.alpha * v + (1-self.alpha) * old for v, old in zip(obs["probabilities"], self.tracks[tid]["probabilities"])]
            self.tracks[tid] = {"age": 0, "box": obs["box"], "probabilities": probs}
            obs["track_id"], obs["probabilities"] = tid, probs
        self.tracks = {k:v for k,v in self.tracks.items() if v["age"] <= self.max_age}
        return observations
