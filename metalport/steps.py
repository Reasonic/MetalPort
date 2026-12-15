"""Request-local reuse policies for iterative inference."""


class StepCache:
    """Reuse at most one consecutive step after a small relative probe change.

    The caller supplies the distance to the probe at the last full evaluation.
    Keep the first and last steps exact. Never share across trajectories.
    """
    def __init__(self, threshold, steps):
        if not 0 < threshold < 1 or steps < 3:
            raise ValueError("Expected a relative threshold in (0,1) and at least three steps")
        self.threshold, self.steps = threshold, steps
        self.index, self.reused = 0, []
        self.anchor = self.value = None

    def evaluate(self, probe, distance, compute):
        i = self.index
        if i >= self.steps:
            raise RuntimeError("Cache exhausted")
        if (1 < i < self.steps-1 and (not self.reused or self.reused[-1] != i-1)
                and 0 <= distance(probe,self.anchor) <= self.threshold):
            self.reused.append(i)
        else:
            self.value = compute()
            self.anchor = probe
        self.index += 1
        return self.value
