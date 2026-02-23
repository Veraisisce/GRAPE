import numpy as np
from collections import deque
import torch


class StoppingCriterion:
    def __init__(
        self,
        mode='min',  # "min" or "max"
        patience=20,
        min_delta_factor=0.0,
        stat_window=10,
        stat_threshold=1e-4,
        use_statistical=True,
        use_patience=True,
        use_relative_std=True,
    ):
        self.stop_on = None
        self.mode = mode
        self.patience = patience
        self.min_delta_factor = min_delta_factor
        self.stat_window = stat_window
        self.stat_threshold = stat_threshold

        self.use_patience = use_patience
        self.use_statistical = use_statistical
        self.use_relative_std = use_relative_std

        self.best = None
        self.counter = 0
        self.metric_history = deque(maxlen=stat_window)

        self.should_stop = False

    def step(self, metric):
        # metric may be a tensor
        if isinstance(metric, torch.Tensor):
            metric = metric.detach().item()

        stop_patience = False
        stop_stat = False

        if self.use_patience:
            stop_patience = self._patience_step(metric)

        if self.use_statistical:
            stop_stat = self._statistical_step(metric)

        self.should_stop = stop_patience or stop_stat
        self.stop_on = 'patience' if stop_patience else 'statistical'
        return self.should_stop

    def _patience_step(self, metric):
        if self.best is None:
            self.best = metric
            return False
        min_delta = self.min_delta_factor * self.best
        improved = (
            metric < self.best - min_delta
            if self.mode == 'min'
            else metric > self.best + min_delta
        )

        if improved:
            self.best = metric
            self.counter = 0
        else:
            self.counter += 1

        return self.counter >= self.patience

    def _statistical_step(self, metric):
        self.metric_history.append(metric)

        if len(self.metric_history) < self.stat_window:
            return False

        values = np.array(self.metric_history)
        std = values.std()

        if self.use_relative_std:
            std = std / (np.abs(values.mean()) + 1e-8)

        if std > self.stat_threshold:
            return False

        # Optional trend check
        diffs = np.diff(values)
        if self.mode == 'min':
            return np.all(diffs <= 0)
        else:
            return np.all(diffs >= 0)
