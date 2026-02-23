from collections import defaultdict


class DynamicLossWeights:
    def __init__(self, weights, cat_min=1, clamp=(0.6, 1.5)):
        self.weights = weights
        self.clamp = clamp
        self.cat_weight_min = cat_min

    def update(self, ema_deltas, ema_losses):
        raw = {k: ema_losses[k] / ema_deltas[k] for k in ema_deltas}
        mean_raw = sum(raw.values()) / len(raw)
        for k in raw:
            w = raw[k] / mean_raw
            self.weights[k] = float(max(self.clamp[0], min(self.clamp[1], w)))
        self.weights['categorical'] = max(self.weights['categorical'], self.cat_weight_min)

    def compute_cont_loss(self, feat_weights, loss_result):
        losses ={}
        losses['continuous'] = sum(
            feat_weights[f] * loss_result['continuous_loss'][f] for f in loss_result['continuous_loss']
        )
        losses['categorical'] = loss_result['categorical_loss']
        return losses

    def total(self, feat_weights, losses):
        losses = self.compute_cont_loss(feat_weights, losses)
        return sum(self.weights[k] * losses[k] for k in losses)



class DynamicFeatureWeights:
    def __init__(self, initial_weights, ema_alpha=0.3, clamp=(0.6, 1.5)):
        self.feat_weights = initial_weights
        self.ema_alpha = ema_alpha
        self.clamp = clamp
        self.history = []

    def update_cont_weights(self, grad_info):

        feat_grad = defaultdict(list)

        for name, g in grad_info.items():
            if name.startswith("Out."):
                feat = name.split(".")[1]
                feat_grad[feat].append(g)

        if not feat_grad:
            return self.feat_weights

        grad_mean = {f: sum(v)/len(v) for f, v in feat_grad.items()}

        inv = {f: 1/(g + 1e-6) for f, g in grad_mean.items()}

        mean_inv = sum(inv.values()) / len(inv)

        # mean normalize
        target = {f: inv[f]/mean_inv for f in inv}

        # EMA smoothing + clamp
        for f, w in target.items():
            old = self.feat_weights[f]
            new = (1-self.ema_alpha)*old + self.ema_alpha*w
            self.feat_weights[f] = float(
                max(self.clamp[0], min(self.clamp[1], new))
            )
        self.history.append(dict(self.feat_weights))

        return dict(self.feat_weights)