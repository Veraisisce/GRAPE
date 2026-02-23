
import torch


class EMALossTracker:
    def __init__(self, alpha=0.05, eps=1e-6):
        self.alpha = alpha
        self.eps = eps
        self.prev = {}
        self.ema_delta = {}
        self.ema_loss = {}

    def update(self, losses):
        for k, v in losses.items():
            v = v.item() if torch.is_tensor(v) else float(v)

            if k not in self.prev:
                self.prev[k] = v
                self.ema_delta[k] = 1.0
                self.ema_loss[k] = abs(v)
            else:
                delta = abs(v - self.prev[k])
                self.ema_delta[k] = (
                    self.alpha * delta + (1 - self.alpha) * self.ema_delta[k]
                )
                self.ema_loss[k] = (
                    self.alpha * abs(v) + (1 - self.alpha) * self.ema_loss[k]
                )
                self.prev[k] = v

    def deltas(self):
        return {k: self.ema_delta[k] + self.eps for k in self.ema_delta}

    def losses(self):
        return {k: self.ema_loss[k] + self.eps for k in self.ema_loss}
