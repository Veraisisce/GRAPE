import torch


class LearningRateScheduler:
    """
    Wrapper for PyTorch LR schedulers to step each epoch.
    """

    def __init__(self, optimizer, scheduler_type='step', **kwargs):
        self.optimizer = optimizer
        if scheduler_type == 'step':
            self.scheduler = torch.optim.lr_scheduler.StepLR(optimizer, **kwargs)
        elif scheduler_type == 'cosine':
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, **kwargs
            )
        elif scheduler_type == 'plateau':
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, **kwargs
            )
        else:
            raise ValueError(f'Unsupported scheduler_type: {scheduler_type}')

        self.scheduler_type = scheduler_type

    def step(self, metric=None):
        # Plateau scheduler requires metric
        if self.scheduler_type == 'plateau' and metric is not None:
            self.scheduler.step(metric)
        else:
            self.scheduler.step()

    def get_lr(self):
        return [group['lr'] for group in self.optimizer.param_groups]
