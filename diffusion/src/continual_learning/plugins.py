from copy import deepcopy
from avalanche.core import SupervisedPlugin
import torch


class OldGeneratorManager:
    _old_generator = None
    _current_experience = None

    @classmethod
    def update_and_get_old_generator(cls, generator, current_experience):

        if cls._current_experience != current_experience:
            cls._current_experience = current_experience
            new_device = generator.device

            if torch.cuda.device_count() > 1:
                new_device = torch.device(torch.device("cuda:1"))

            cls._old_generator = deepcopy(generator)
            cls._old_generator.to(new_device)
            cls._old_generator.eval()

        return cls._old_generator


class UpdatedGenerativeReplayPlugin(SupervisedPlugin):

    def __init__(
        self,
        generator_strategy=None,
        untrained_solver: bool = True,
        replay_size: int = None,
        increasing_replay_size: bool = False,
        # T: float = 2.0,
    ):
        super().__init__()
        self.generator_strategy = generator_strategy
        if self.generator_strategy:
            self.generator = generator_strategy.model
        else:
            self.generator = None
        self.untrained_solver = untrained_solver
        self.model_is_generator = False
        self.replay_size = replay_size
        self.increasing_replay_size = increasing_replay_size

    def before_training(self, strategy, *args, **kwargs):

        if not self.generator_strategy:
            self.generator_strategy = strategy
            self.generator = strategy.model
            self.model_is_generator = True

    def before_training_exp(
        self, strategy, num_workers: int = 0, shuffle: bool = True, **kwargs
    ):
        if self.untrained_solver:
            return
        
        self.old_generator = OldGeneratorManager.update_and_get_old_generator(
            self.generator, strategy.experience.current_experience
        )

        if not self.model_is_generator:
            self.old_model = deepcopy(strategy.model)

            if torch.cuda.device_count() > 1:
                self.old_model.to(torch.device(torch.device("cuda:1")))

            self.old_model.eval()

        torch.cuda.empty_cache()

    def after_training_exp(
        self, strategy, num_workers: int = 0, shuffle: bool = True, **kwargs
    ):
        self.untrained_solver = False

    def before_training_iteration(self, strategy, **kwargs):
        if self.untrained_solver:
            return
        
        self.current_batch_size = len(strategy.mbatch[0])
        
        if self.replay_size:
            number_replays_to_generate = self.replay_size
        else:
            if self.increasing_replay_size:
                number_replays_to_generate = len(strategy.mbatch[0]) * (
                    strategy.experience.current_experience
                )
            else:
                number_replays_to_generate = len(strategy.mbatch[0])
            
        replay = self.old_generator.generate(number_replays_to_generate).to(strategy.device)
        strategy.mbatch[0] = torch.cat([strategy.mbatch[0], replay], dim=0)

        if not self.model_is_generator:
            if torch.cuda.device_count() > 1:
                replay_in_old_device = replay.to(torch.device(torch.device("cuda:1")))
            else:
                replay_in_old_device = replay

            with torch.no_grad():
                replay_output = self.old_model(replay_in_old_device)
        else:
            replay_output = torch.zeros(replay.shape[0])

        replay_output = replay_output.to(strategy.device)

        if replay_output.ndim > 1:
            strategy.mbatch[1] = torch.nn.functional.one_hot(
                        strategy.mbatch[1], num_classes=replay_output.shape[1]
                    ).to(strategy.device)

        strategy.mbatch[1] = torch.cat(
            [strategy.mbatch[1], replay_output], dim=0
        )

        strategy.mbatch[-1] = torch.cat(
            [
                strategy.mbatch[-1],
                torch.ones(replay.shape[0]).to(strategy.device)
                * strategy.mbatch[-1][0],
            ],
            dim=0,
        )


class TrainGeneratorAfterExpPlugin(SupervisedPlugin):

    def after_training_exp(self, strategy, **kwargs):
        for plugin in strategy.plugins:
            if type(plugin) is UpdatedGenerativeReplayPlugin:
                plugin.generator_strategy.train(strategy.experience)
