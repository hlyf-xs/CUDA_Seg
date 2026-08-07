import torch
import cv2
from typing import Optional, Iterable, List, Union, Sequence, Tuple, Dict
from copy import deepcopy
import torch.nn.functional as F

from torch import nn
from torch.optim import Optimizer

from avalanche.training.plugins.evaluation import default_evaluator
from avalanche.training.plugins import (
    SupervisedPlugin,
    EvaluationPlugin,
)

from avalanche.benchmarks import CLExperience, CLStream
from avalanche.training.templates.base import BaseTemplate
from avalanche.training.templates import SupervisedTemplate
from avalanche.logging import InteractiveLogger
from diffusers import SchedulerMixin


from typing import Optional, List, Union, Iterable

from torch.optim import Optimizer
from torchvision import models

from src.continual_learning.plugins import UpdatedGenerativeReplayPlugin, TrainGeneratorAfterExpPlugin, \
    OldGeneratorManager


class WeightedSoftGenerativeReplay(SupervisedTemplate):

    def __init__(
            self,
            model: nn.Module,
            optimizer: Optimizer,
            criterion=nn.CrossEntropyLoss(),
            train_mb_size: int = 1,
            train_epochs: int = 1,
            eval_mb_size: int = None,
            device=None,
            plugins: Optional[List[SupervisedPlugin]] = None,
            evaluator: EvaluationPlugin = default_evaluator(),
            eval_every=-1,
            generator_strategy: BaseTemplate = None,
            replay_size: int = None,
            increasing_replay_size: bool = False,
            T: float = 2.0,
            **base_kwargs
    ):
        if generator_strategy is not None:
            self.generator_strategy = generator_strategy
        else:
            raise ValueError("Please provide a generator strategy.")

        rp = UpdatedGenerativeReplayPlugin(
            generator_strategy=self.generator_strategy,
            replay_size=replay_size,
            increasing_replay_size=increasing_replay_size,
        )

        tgp = TrainGeneratorAfterExpPlugin()

        if plugins is None:
            plugins = [tgp, rp]
        else:
            plugins.append(tgp)
            plugins.append(rp)

        self.untrained_solver = True
        self.replay_size = replay_size
        self.T = T

        super().__init__(
            model,
            optimizer,
            criterion,
            train_mb_size=train_mb_size,
            train_epochs=train_epochs,
            eval_mb_size=eval_mb_size,
            device=device,
            plugins=plugins,
            evaluator=evaluator,
            eval_every=eval_every,
            **base_kwargs
        )

    def criterion(self):

        if self.experience.current_experience == 0 or not self.model.training:
            return self._criterion(self.mb_output, self.mb_y)

        row_sums = torch.sum(self.mb_y, dim=1)
        not_sum_one_mask = (row_sums != 1.0)
        index = torch.nonzero(not_sum_one_mask, as_tuple=False)

        if index.numel() > 0:
            start_of_replay = index[0, 0].item()
        else:
            return self._criterion(self.mb_output, self.mb_y)

        real_data_loss = self._criterion(
            self.mb_output[:start_of_replay], self.mb_y[:start_of_replay])

        mb_y_replay = self.mb_y[start_of_replay:]

        mb_y_replay = mb_y_replay / self.T
        mb_y_replay = mb_y_replay.log_softmax(dim=1)

        output_replay = self.mb_output[start_of_replay:]
        output_replay = output_replay / self.T
        output_replay = output_replay.softmax(dim=1)

        replay_data_loss = -output_replay * mb_y_replay
        replay_data_loss = replay_data_loss.sum(dim=1).mean()
        replay_data_loss = replay_data_loss * self.T ** 2

        return ((1 / (self.experience.current_experience + 1)) * real_data_loss
                + (1 - (1 / (self.experience.current_experience + 1))) * replay_data_loss)


def get_default_generator_logger():
    return EvaluationPlugin(
        loggers=[InteractiveLogger()]
    )


class BaseDiffusionTraining(SupervisedTemplate):

    def __init__(
            self,
            model: nn.Module,
            scheduler: SchedulerMixin,
            optimizer: Optimizer,
            criterion=nn.MSELoss(),
            train_mb_size: int = 1,
            train_epochs: int = 1,
            eval_mb_size: int = None,
            device=None,
            plugins: Optional[List[SupervisedPlugin]] = None,
            evaluator: EvaluationPlugin = get_default_generator_logger(),
            eval_every=-1,
            train_timesteps: int = 1000,
            replay_start_timestep: int = 0,
            generation_timesteps: int = 10,
            lambd: float = 1,
            weight_replay_loss: bool = True,
            **base_kwargs
    ):
        super().__init__(
            model,
            optimizer,
            criterion,
            train_mb_size=train_mb_size,
            train_epochs=train_epochs,
            eval_mb_size=eval_mb_size,
            device=device,
            plugins=plugins,
            evaluator=evaluator,
            eval_every=eval_every,
            **base_kwargs
        )
        self.scheduler = scheduler
        self.train_timesteps = train_timesteps
        self.generation_timesteps = generation_timesteps
        self.old_model = None
        self.untrained_generator = True
        self.train_exp_id = 0
        self.replay_start_timestep = replay_start_timestep
        self.lambd = lambd
        self.weight_replay_loss = weight_replay_loss

    def generate_samples(self, batch_size):
        return self.model.generate(batch_size, output_type="torch")

    def criterion(self):
        if self.experience.current_experience == 0 or not self.model.training:
            return self._criterion(self.noise_x, self.mb_output), torch.zeros(1).to(self.device)

        start_of_replay = self.mb_x.shape[0]

        real_data_loss = self._criterion(
            self.noise_x[:start_of_replay], self.mb_output[:start_of_replay])
        replay_data_loss = self._criterion(
            self.noise_x[start_of_replay:], self.mb_output[start_of_replay:]) * self.lambd

        return real_data_loss, replay_data_loss

    def forward(self):
        raise NotImplementedError

    def training_epoch(self, **kwargs):
        for self.mbatch in self.dataloader:
            if self._stop_training:
                break

            batch_size = self.mbatch[0].shape[0]

            self.noise_x = torch.randn(self.mbatch[0].shape).to(self.device)
            self.timesteps = torch.randint(
                0, self.scheduler.config.num_train_timesteps, (batch_size,), device=self.device
            ).long()

            self._unpack_minibatch()
            self._before_training_iteration(**kwargs)

            self.optimizer.zero_grad()
            self.loss = 0

            # Forward
            self._before_forward(**kwargs)
            self.mb_output = self.forward()
            self._after_forward(**kwargs)

            self.data_loss, self.replay_loss = self.criterion()
            replay_weight = 1 - (1 / (self.experience.current_experience + 1))

            if self.weight_replay_loss:
                self.loss += (1 - replay_weight) * self.data_loss + \
                             replay_weight * self.replay_loss
            else:
                self.loss += self.data_loss + self.replay_loss

            self._before_backward(**kwargs)
            self.backward()
            self._after_backward(**kwargs)

            self._before_update(**kwargs)

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

            self.optimizer_step()
            self._after_update(**kwargs)

            self._after_training_iteration(**kwargs)

    def _before_training_exp(self, **kwargs):
        self.train_exp_id = self.experience.current_experience

        if self.untrained_generator:
            return super()._before_training_exp(**kwargs)

        self.old_model = OldGeneratorManager.update_and_get_old_generator(
            self.model, self.experience.current_experience
        )

        self.old_model.to(self.device)
        self.old_model.eval()

        for p in self.old_model.parameters():
            p.requires_grad = False

        return super()._before_training_exp(**kwargs)

    def _after_training_exp(self, **kwargs):
        self.untrained_generator = False
        return super()._after_training_exp(**kwargs)

    def eval_epoch(self, **kwargs):

        for self.mbatch in self.dataloader:
            self._unpack_minibatch()
            self._before_eval_iteration(**kwargs)

            self._before_eval_forward(**kwargs)

            self.mb_output = None
            self._after_eval_forward(**kwargs)

            self._after_eval_iteration(**kwargs)

    @torch.no_grad()
    def eval(
            self,
            exp_list: Union[CLExperience, CLStream],
            **kwargs,
    ):

        prev_train_state = self._save_train_state()
        self.is_training = False
        self.model.eval()

        if not isinstance(exp_list, Iterable):
            exp_list = [exp_list]
        self.current_eval_stream = exp_list

        self._before_eval(**kwargs)
        for self.experience in exp_list:
            # We don't need to evaluate experiences that have not been trained yet.
            if self.experience.current_experience > self.train_exp_id:
                continue
            self._before_eval_exp(**kwargs)
            self._eval_exp(**kwargs)
            self._after_eval_exp(**kwargs)

        self._after_eval(**kwargs)

        self._load_train_state(prev_train_state)


class PartialGenerationDistillationDiffusionTraining(BaseDiffusionTraining):
    def __init__(self,
                 teacher_steps: int,
                 teacher_eta: float,
                 *args, **kwargs
                 ):
        self.teacher_steps = teacher_steps
        self.teacher_eta = teacher_eta
        super().__init__(*args, **kwargs)

    def forward(self):
        batch_size = self.mbatch[0].shape[0]
        noisy_images = self.scheduler.add_noise(
            self.mbatch[0], self.noise_x, self.timesteps)

        if not self.untrained_generator:
            assert self.old_model is not None
            timesteps_replay = torch.randint(
                self.replay_start_timestep, self.scheduler.config.num_train_timesteps, (
                    batch_size,), device=self.device
            ).long()

            if torch.cuda.device_count() > 1:
                timesteps_replay_in_old_generator = timesteps_replay.to(torch.device("cuda:1"))
            else:
                timesteps_replay_in_old_generator = timesteps_replay

            replay_images = self.old_model.generate(
                batch_size,
                timesteps_replay_in_old_generator,
                generation_steps=self.teacher_steps,
                eta=self.teacher_eta
            ).to(self.device)

            if torch.cuda.device_count() > 1:
                replay_images_in_old_generator = replay_images.to(torch.device("cuda:1"))
            else:
                replay_images_in_old_generator = replay_images

            with torch.no_grad():
                noise_prediction = self.old_model(
                    replay_images_in_old_generator,
                    timesteps_replay_in_old_generator,
                    return_dict=False
                )[0].to(self.device)

            noisy_images = torch.cat([noisy_images, replay_images], dim=0)
            self.noise_x = torch.cat([self.noise_x, noise_prediction], dim=0)
            self.timesteps = torch.cat(
                [self.timesteps, timesteps_replay], dim=0)

        return self.model(noisy_images, self.timesteps, return_dict=False)[0]


class VGG16StyleEncoder(nn.Module):

    def __init__(
        self,
        layer: str = "relu3_3",
        pretrained: bool = True,
        input_range: str = "minus_one_one",
    ):
        super().__init__()

        if input_range not in ["minus_one_one", "zero_one"]:
            raise ValueError(
                "input_range should be 'minus_one_one' or 'zero_one'."
            )

        self.input_range = input_range

        weights = models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        vgg = models.vgg16(weights=weights).features

        layer_to_idx = {
            "relu1_2": 3,
            "relu2_2": 8,
            "relu3_3": 15,
            "relu4_3": 22,
        }

        if layer not in layer_to_idx:
            raise ValueError(
                f"Unsupported VGG layer: {layer}. "
                f"Choose from {list(layer_to_idx.keys())}."
            )

        end_idx = layer_to_idx[layer]
        self.features = nn.Sequential(*list(vgg.children())[: end_idx + 1])

        for p in self.parameters():
            p.requires_grad = False

        self.eval()

        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        if x.dim() != 4:
            raise ValueError(
                f"Expected input shape [B, C, H, W], but got {x.shape}."
            )

        # Convert image range to [0, 1].
        if self.input_range == "minus_one_one":
            x = (x + 1.0) / 2.0

        x = x.clamp(0.0, 1.0)

        # VGG16 requires 3-channel input.
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        elif x.shape[1] != 3:
            raise ValueError(
                f"VGG16StyleEncoder expects 1 or 3 channels, "
                f"but got {x.shape[1]} channels."
            )

        # ImageNet normalization.
        x = (x - self.mean) / self.std

        return self.features(x)


class DSAGRDiffusionTraining(BaseDiffusionTraining):

    def __init__(
        self,
        model: nn.Module,
        scheduler,
        optimizer: Optimizer,
        style_encoder: Optional[nn.Module] = None,
        criterion=nn.MSELoss(),
        train_mb_size: int = 1,
        train_epochs: int = 1,
        eval_mb_size: int = None,
        device=None,
        plugins: Optional[List] = None,
        evaluator=None,
        eval_every: int = -1,
        train_timesteps: int = 1000,
        replay_start_timestep: int = 0,
        generation_timesteps: int = 10,
        lambd: float = 1.0,
        weight_replay_loss: bool = True,
        lambda_traj: float = 1.0,
        lambda_con: float = 0.1,
        style_eps: float = 1e-5,
        append_replay_in_strategy: bool = False,
        **base_kwargs,
    ):
        super().__init__(
            model=model,
            scheduler=scheduler,
            optimizer=optimizer,
            criterion=criterion,
            train_mb_size=train_mb_size,
            train_epochs=train_epochs,
            eval_mb_size=eval_mb_size,
            device=device,
            plugins=plugins,
            evaluator=evaluator,
            eval_every=eval_every,
            train_timesteps=train_timesteps,
            replay_start_timestep=replay_start_timestep,
            generation_timesteps=generation_timesteps,
            lambd=lambd,
            weight_replay_loss=weight_replay_loss,
            **base_kwargs,
        )

        self.style_encoder = style_encoder
        self.lambda_traj = lambda_traj
        self.lambda_con = lambda_con
        self.style_eps = style_eps
        self.append_replay_in_strategy = append_replay_in_strategy

        self.real_batch_size = None
        self.noisy_x = None

        self.loss_diff = None
        self.loss_diff_real = None
        self.loss_diff_replay = None
        self.loss_traj = None
        self.loss_con = None

        if self.style_encoder is not None:
            self.style_encoder.to(self.device)
            self.style_encoder.eval()
            for p in self.style_encoder.parameters():
                p.requires_grad = False

    def _model_forward(
        self,
        model: nn.Module,
        noisy_x: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:

        output = model(noisy_x, timesteps)

        if hasattr(output, "sample"):
            output = output.sample
        elif isinstance(output, (tuple, list)):
            output = output[0]

        return output

    def forward(self):

        self.noisy_x = self.scheduler.add_noise(
            self.mb_x,
            self.noise_x,
            self.timesteps,
        )

        pred_noise = self._model_forward(
            self.model,
            self.noisy_x,
            self.timesteps,
        )

        return pred_noise

    def _predict_x0_from_noise(
        self,
        noisy_x: torch.Tensor,
        pred_noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:

        alphas_cumprod = self.scheduler.alphas_cumprod.to(noisy_x.device)
        alpha_t = alphas_cumprod[timesteps].view(-1, 1, 1, 1)

        prediction_type = getattr(
            self.scheduler.config,
            "prediction_type",
            "epsilon",
        )

        if prediction_type == "epsilon":
            x0_pred = (
                noisy_x - torch.sqrt(1.0 - alpha_t) * pred_noise
            ) / torch.sqrt(alpha_t)

        elif prediction_type == "sample":
            x0_pred = pred_noise

        elif prediction_type == "v_prediction":
            x0_pred = (
                torch.sqrt(alpha_t) * noisy_x
                - torch.sqrt(1.0 - alpha_t) * pred_noise
            )

        else:
            raise ValueError(
                f"Unsupported scheduler prediction_type: {prediction_type}"
            )

        return x0_pred.clamp(-1.0, 1.0)

    def _channel_stats(self, feat: torch.Tensor):

        dims = tuple(range(2, feat.dim()))
        mean = feat.mean(dim=dims, keepdim=True)
        std = feat.var(dim=dims, keepdim=True, unbiased=False).sqrt()

        return mean, std + self.style_eps

    def _adain_style_target(
        self,
        f_r: torch.Tensor,
        f_c: torch.Tensor,
    ) -> torch.Tensor:

        mu_r, std_r = self._channel_stats(f_r)
        mu_c, std_c = self._channel_stats(f_c)

        f_g = std_c * ((f_r - mu_r) / std_r) + mu_c

        return f_g

    def _trajectory_consistency_loss(self, n_real: int) -> torch.Tensor:

        if self.old_model is None:
            return torch.zeros((), device=self.device)

        if self.mb_output.shape[0] <= n_real:
            return torch.zeros((), device=self.device)

        noisy_replay = self.noisy_x[n_real:]
        t_replay = self.timesteps[n_real:]
        pred_replay = self.mb_output[n_real:]

        with torch.no_grad():
            self.old_model.eval()
            old_pred_replay = self._model_forward(
                self.old_model,
                noisy_replay,
                t_replay,
            )

        loss_traj = F.mse_loss(pred_replay, old_pred_replay)
        return loss_traj

    def _content_preserving_style_loss(self, n_real: int) -> torch.Tensor:

        if self.style_encoder is None:
            return torch.zeros((), device=self.device)

        if self.mb_output.shape[0] <= n_real:
            return torch.zeros((), device=self.device)

        current_x = self.mb_x[:n_real]

        noisy_replay = self.noisy_x[n_real:]
        pred_noise_replay = self.mb_output[n_real:]
        t_replay = self.timesteps[n_real:]

        x0_replay_pred = self._predict_x0_from_noise(
            noisy_replay,
            pred_noise_replay,
            t_replay,
        )

        # Match each replay sample with a current-domain image.
        if current_x.shape[0] != x0_replay_pred.shape[0]:
            rand_idx = torch.randint(
                low=0,
                high=current_x.shape[0],
                size=(x0_replay_pred.shape[0],),
                device=current_x.device,
            )
            current_x = current_x[rand_idx]

        f_r = self.style_encoder(x0_replay_pred)

        with torch.no_grad():
            f_c = self.style_encoder(current_x)

        f_g = self._adain_style_target(f_r, f_c)

        loss_con = F.mse_loss(f_r, f_g.detach())

        return loss_con

    @torch.no_grad()
    def _maybe_append_replay_samples(self):

        if not self.append_replay_in_strategy:
            return

        if self.old_model is None:
            return

        if self.experience.current_experience == 0:
            return

        # Generate replay images from the old generator.
        replay_x = self.old_model.generate(
            self.real_batch_size,
            output_type="torch",
        )

        if hasattr(replay_x, "images"):
            replay_x = replay_x.images
        elif isinstance(replay_x, (tuple, list)):
            replay_x = replay_x[0]

        replay_x = replay_x.to(self.device)

        current_x = self.mb_x

        if replay_x.shape[1:] != current_x.shape[1:]:
            raise ValueError(
                f"Replay sample shape {replay_x.shape} does not match "
                f"current batch shape {current_x.shape}."
            )

        new_x = torch.cat([current_x, replay_x], dim=0)

        mbatch = list(self.mbatch)
        mbatch[0] = new_x

        if len(mbatch) > 1 and torch.is_tensor(mbatch[1]):
            y = mbatch[1].to(self.device)

            dummy_y = torch.zeros(
                (replay_x.shape[0],) + tuple(y.shape[1:]),
                dtype=y.dtype,
                device=y.device,
            )

            mbatch[1] = torch.cat([y, dummy_y], dim=0)

        if len(mbatch) > 2 and torch.is_tensor(mbatch[2]):
            task_y = mbatch[2].to(self.device)

            if task_y.dim() > 0:
                dummy_task_y = torch.full(
                    (replay_x.shape[0],) + tuple(task_y.shape[1:]),
                    fill_value=self.experience.current_experience,
                    dtype=task_y.dtype,
                    device=task_y.device,
                )

                mbatch[2] = torch.cat([task_y, dummy_task_y], dim=0)

        self.mbatch = tuple(mbatch)

        self._unpack_minibatch()

    def criterion(self):

        n_real = self.real_batch_size

        loss_diff_real = self._criterion(
            self.noise_x[:n_real],
            self.mb_output[:n_real],
        )

        if self.mb_output.shape[0] > n_real:
            loss_diff_replay = self._criterion(
                self.noise_x[n_real:],
                self.mb_output[n_real:],
            ) * self.lambd
        else:
            loss_diff_replay = torch.zeros((), device=self.device)

        loss_traj = self._trajectory_consistency_loss(n_real)
        loss_con = self._content_preserving_style_loss(n_real)

        return loss_diff_real, loss_diff_replay, loss_traj, loss_con

    def training_epoch(self, **kwargs):
        for self.mbatch in self.dataloader:
            if self._stop_training:
                break

            self._unpack_minibatch()

            self.real_batch_size = self.mb_x.shape[0]

            self._before_training_iteration(**kwargs)

            self._maybe_append_replay_samples()

            batch_size = self.mb_x.shape[0]

            self.noise_x = torch.randn_like(self.mb_x).to(self.device)

            self.timesteps = torch.randint(
                0,
                self.scheduler.config.num_train_timesteps,
                (batch_size,),
                device=self.device,
            ).long()

            self.optimizer.zero_grad()
            self.loss = 0

            self._before_forward(**kwargs)
            self.mb_output = self.forward()
            self._after_forward(**kwargs)

            (
                self.loss_diff_real,
                self.loss_diff_replay,
                self.loss_traj,
                self.loss_con,
            ) = self.criterion()

            self.data_loss = self.loss_diff_real
            self.replay_loss = self.loss_diff_replay

            replay_weight = 1 - (1 / (self.experience.current_experience + 1))

            if self.weight_replay_loss:
                self.loss_diff = (
                    (1 - replay_weight) * self.loss_diff_real
                    + replay_weight * self.loss_diff_replay
                )
            else:
                self.loss_diff = self.loss_diff_real + self.loss_diff_replay

            self.loss = (
                self.loss_diff
                + self.lambda_traj * self.loss_traj
                + self.lambda_con * self.loss_con
            )

            self._before_backward(**kwargs)
            self.backward()
            self._after_backward(**kwargs)

            self._before_update(**kwargs)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer_step()
            self._after_update(**kwargs)

            self._after_training_iteration(**kwargs)

