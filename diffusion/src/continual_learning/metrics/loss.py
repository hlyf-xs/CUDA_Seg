
from typing import List, Dict

import torch
from torch import Tensor

from avalanche.evaluation import PluginMetric, Metric, GenericPluginMetric
from avalanche.evaluation.metrics.mean import Mean
from avalanche.evaluation.metric_utils import phase_and_task
from collections import defaultdict


class LossMetric(Metric[float]):

    def __init__(self):
        self._mean_loss = Mean()


    @torch.no_grad()
    def update(self, loss: Tensor, patterns: int) -> None:

        self._mean_loss.update(torch.mean(loss), weight=patterns)

    def result(self) -> float:
        return self._mean_loss.result()

    def reset(self) -> None:
        self._mean_loss.reset()


class TaskAwareLoss(Metric[float]):

    def __init__(self):

        self._mean_loss = defaultdict(Mean)

    @torch.no_grad()
    def update(self, loss: Tensor, patterns: int, task_label: int) -> None:

        self._mean_loss[task_label].update(torch.mean(loss), weight=patterns)

    def result(self, task_label=None) -> Dict[int, float]:
        assert task_label is None or isinstance(task_label, int)
        if task_label is None:
            return {k: v.result() for k, v in self._mean_loss.items()}
        else:
            return {task_label: self._mean_loss[task_label].result()}

    def reset(self, task_label=None) -> None:
        assert task_label is None or isinstance(task_label, int)
        if task_label is None:
            self._mean_loss = defaultdict(Mean)
        else:
            self._mean_loss[task_label].reset()


class LossPluginMetric(GenericPluginMetric[float]):
    def __init__(self, reset_at, emit_at, mode, split_by_task=False):
        self.split_by_task = split_by_task
        if self.split_by_task:
            self._loss = TaskAwareLoss()
        else:
            self._loss = LossMetric()
        super(LossPluginMetric, self).__init__(
            self._loss, reset_at, emit_at, mode
        )

    def reset(self, strategy=None) -> None:
        self._metric.reset()

    def result(self, strategy=None) -> float:
        return self._metric.result()

    def update(self, strategy):
        if self.split_by_task:
            self._loss.update(
                loss=strategy.loss,
                patterns=len(strategy.mb_y),
                task_label=strategy.mb_task_id,
            )
        else:
            self._loss.update(strategy.loss, patterns=len(strategy.mb_y))


class MinibatchLoss(LossPluginMetric):

    def __init__(self):

        super(MinibatchLoss, self).__init__(
            reset_at="iteration", emit_at="iteration", mode="train"
        )

    def __str__(self):
        return "Loss_MB"


class EpochLoss(LossPluginMetric):

    def __init__(self):

        super(EpochLoss, self).__init__(
            reset_at="epoch", emit_at="epoch", mode="train"
        )

    def __str__(self):
        return "Loss_Epoch"


class RunningEpochLoss(LossPluginMetric):

    def __init__(self):

        super(RunningEpochLoss, self).__init__(
            reset_at="epoch", emit_at="iteration", mode="train"
        )

    def __str__(self):
        return "RunningLoss_Epoch"


class ExperienceLoss(LossPluginMetric):

    def __init__(self):

        super(ExperienceLoss, self).__init__(
            reset_at="experience", emit_at="experience", mode="eval"
        )

    def __str__(self):
        return "Loss_Exp"


class StreamLoss(LossPluginMetric):

    def __init__(self):
        super(StreamLoss, self).__init__(
            reset_at="stream", emit_at="stream", mode="eval"
        )

    def __str__(self):
        return "Loss_Stream"


class DataLossPluginMetric(GenericPluginMetric[float]):
    def __init__(self, reset_at, emit_at, mode, split_by_task=False):
        self.split_by_task = split_by_task
        if self.split_by_task:
            self._loss = TaskAwareLoss()
        else:
            self._loss = LossMetric()
        super(DataLossPluginMetric, self).__init__(
            self._loss, reset_at, emit_at, mode
        )

    def reset(self, strategy=None) -> None:
        self._metric.reset()

    def result(self, strategy=None) -> float:
        return self._metric.result()

    def update(self, strategy):
        if self.split_by_task:
            self._loss.update(
                loss=strategy.data_loss,
                patterns=len(strategy.mb_y),
                task_label=strategy.mb_task_id,
            )
        else:
            self._loss.update(strategy.data_loss, patterns=len(strategy.mb_y))


class MinibatchDataLoss(DataLossPluginMetric):
    def __init__(self):
        super(MinibatchDataLoss, self).__init__(
            reset_at="iteration", emit_at="iteration", mode="train"
        )

    def __str__(self):
        return "Data_Loss_MB"


class EpochDataLoss(DataLossPluginMetric):
    def __init__(self):
        super(EpochDataLoss, self).__init__(
            reset_at="epoch", emit_at="epoch", mode="train"
        )

    def __str__(self):
        return "Data_Loss_Epoch"


class RunningEpochDataLoss(DataLossPluginMetric):
    def __init__(self):
        super(RunningEpochDataLoss, self).__init__(
            reset_at="epoch", emit_at="iteration", mode="train"
        )

    def __str__(self):
        return "Data_RunningLoss_Epoch"


class ExperienceDataLoss(DataLossPluginMetric):
    def __init__(self):
        super(ExperienceDataLoss, self).__init__(
            reset_at="experience", emit_at="experience", mode="eval"
        )

    def __str__(self):
        return "Data_Loss_Exp"


class StreamDataLoss(DataLossPluginMetric):
    def __init__(self):
        super(StreamDataLoss, self).__init__(
            reset_at="stream", emit_at="stream", mode="eval"
        )

    def __str__(self):
        return "Data_Loss_Stream"
    

class ReplayLossPluginMetric(GenericPluginMetric[float]):
    def __init__(self, reset_at, emit_at, mode, split_by_task=False):
        self.split_by_task = split_by_task
        if self.split_by_task:
            self._loss = TaskAwareLoss()
        else:
            self._loss = LossMetric()
        super(ReplayLossPluginMetric, self).__init__(
            self._loss, reset_at, emit_at, mode
        )

    def reset(self, strategy=None) -> None:
        self._metric.reset()

    def result(self, strategy=None) -> float:
        return self._metric.result()

    def update(self, strategy):
        if self.split_by_task:
            self._loss.update(
                loss=strategy.replay_loss,
                patterns=len(strategy.mb_y),
                task_label=strategy.mb_task_id,
            )
        else:
            self._loss.update(strategy.replay_loss, patterns=len(strategy.mb_y))


class MinibatchReplayLoss(ReplayLossPluginMetric):
    def __init__(self):
        super(MinibatchReplayLoss, self).__init__(
            reset_at="iteration", emit_at="iteration", mode="train"
        )

    def __str__(self):
        return "Replay_Loss_MB"


class EpochReplayLoss(ReplayLossPluginMetric):
    def __init__(self):
        super(EpochReplayLoss, self).__init__(
            reset_at="epoch", emit_at="epoch", mode="train"
        )

    def __str__(self):
        return "Replay_Loss_Epoch"


class RunningEpochReplayLoss(ReplayLossPluginMetric):
    def __init__(self):
        super(RunningEpochReplayLoss, self).__init__(
            reset_at="epoch", emit_at="iteration", mode="train"
        )

    def __str__(self):
        return "Data_RunningLoss_Epoch"


class ExperienceReplayLoss(ReplayLossPluginMetric):
    def __init__(self):
        super(ExperienceReplayLoss, self).__init__(
            reset_at="experience", emit_at="experience", mode="eval"
        )

    def __str__(self):
        return "Replay_Loss_Exp"


class StreamReplayLoss(ReplayLossPluginMetric):
    def __init__(self):
        super(StreamReplayLoss, self).__init__(
            reset_at="stream", emit_at="stream", mode="eval"
        )

    def __str__(self):
        return "Replay_Loss_Stream"


def loss_metrics(
    *,
    minibatch=False,
    epoch=False,
    epoch_running=False,
    experience=False,
    stream=False
) -> List[PluginMetric]:

    metrics = []
    if minibatch:
        metrics.append(MinibatchLoss())

    if epoch:
        metrics.append(EpochLoss())

    if epoch_running:
        metrics.append(RunningEpochLoss())

    if experience:
        metrics.append(ExperienceLoss())

    if stream:
        metrics.append(StreamLoss())

    return metrics


def data_loss_metrics(
    *,
    minibatch=False,
    epoch=False,
    epoch_running=False,
    experience=False,
    stream=False
) -> List[PluginMetric]:
    metrics = []
    if minibatch:
        metrics.append(MinibatchDataLoss())

    if epoch:
        metrics.append(EpochDataLoss())

    if epoch_running:
        metrics.append(RunningEpochDataLoss())

    if experience:
        metrics.append(ExperienceDataLoss())

    if stream:
        metrics.append(StreamDataLoss())

    return metrics


def replay_loss_metrics(
    *,
    minibatch=False,
    epoch=False,
    epoch_running=False,
    experience=False,
    stream=False
) -> List[PluginMetric]:
    metrics = []
    if minibatch:
        metrics.append(MinibatchReplayLoss())

    if epoch:
        metrics.append(EpochReplayLoss())

    if epoch_running:
        metrics.append(RunningEpochReplayLoss())

    if experience:
        metrics.append(ExperienceReplayLoss())

    if stream:
        metrics.append(StreamReplayLoss())

    return metrics


__all__ = [
    "LossMetric",
    "TaskAwareLoss",
    "MinibatchLoss",
    "EpochLoss",
    "RunningEpochLoss",
    "ExperienceLoss",
    "StreamLoss",
    "DataLossPluginMetric",
    "MinibatchDataLoss",
    "EpochDataLoss",
    "RunningEpochDataLoss",
    "ExperienceDataLoss",
    "StreamDataLoss",
    "ReplayLossPluginMetric",
    "MinibatchReplayLoss",
    "EpochReplayLoss",
    "RunningEpochReplayLoss",
    "ExperienceReplayLoss",
    "StreamReplayLoss",
    "loss_metrics",
    "data_loss_metrics",
    "replay_loss_metrics",
]
