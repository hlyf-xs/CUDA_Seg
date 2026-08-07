import os
import argparse
import torch
import torch.optim.lr_scheduler

from diffusers import UNet2DModel
from torch.nn import CrossEntropyLoss

from avalanche.training import Naive
from src.datasets.continual_domain_mnms import create_domain_incremental_benchmark
from avalanche.models import SimpleMLP
from avalanche.evaluation.metrics import (
    forgetting_metrics,
    accuracy_metrics,
)
from avalanche.logging import WandBLogger
from avalanche.training.plugins import EvaluationPlugin
from avalanche.training.determinism.rng_manager import RNGManager
from avalanche.training.plugins.checkpoint import CheckpointPlugin, FileSystemCheckpointStorage

from src.continual_learning.strategies import (
    WeightedSoftGenerativeReplay,
    PartialGenerationDistillationDiffusionTraining,
    DSAGRDiffusionTraining,
    VGG16StyleEncoder
)

from src.continual_learning.metrics.diffusion_metrics import DiffusionMetricsMetric
from src.continual_learning.metrics.loss import loss_metrics, replay_loss_metrics, data_loss_metrics
from src.continual_learning.loggers import TextLogger, CSVLogger
from src.pipelines.pipeline_ddim import DDIMPipeline
from src.schedulers.scheduler_ddim import DDIMScheduler
from src.common.utils import get_configuration
from src.common.diffusion_utils import wrap_in_pipeline, generate_diffusion_samples
from src.models.simple_cnn import SimpleCNN


def __parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="mnms",
                        choices=["myo", "mnms"],
                        help="Dataset to use for the benchmark")
    parser.add_argument("--kld_clf_path", type=str, default="weights/cnn_fmnist/",
                        help="Path to the root directory of the KLD classifier weights")
    parser.add_argument("--image_size", type=int, default=128,
                        help="Image size to use for the benchmark")

    parser.add_argument("--generator_type", type=str, default="diffusion",
                        choices=["diffusion", "None"],
                        help="Type of generator to use for generative replay (default: diffusion, None to only train the solver)")
    parser.add_argument("--generator_config_path", type=str,
                        default="configs/model/ddim_medium_128_128.json",
                        help="Path to the configuration file of the generator")
    parser.add_argument("--generator_strategy_config_path",
                        type=str, default="configs/strategy/diffusion_dsa_gr.json",
                        help="Path to the configuration file of the generator strategy")
    
    parser.add_argument("--lambd", type=float, default=20,
                        help="Lambda parameter used in the generative replay loss of the generator")
    parser.add_argument("--generation_steps", type=int, default=10,
                        help="Number of steps to use for the diffusion process in evaluation and generative replay of the classifier") 
    parser.add_argument("--eta", type=float, default=0.0,
                        help="Eta parameter used in the generative replay loss of the generator")
    
    parser.add_argument("--solver_type", type=str, default="cnn",
                        choices=["mlp", "cnn", "None"],
                        help="Type of solver to use for the benchmark (default: cnn, None to only train the generator)")
    parser.add_argument("--solver_config_path", type=str,
                        default="configs/model/cnn.json",
                        help="Path to the configuration file of the solver")
    parser.add_argument("--solver_strategy_config_path", type=str,
                        default="configs/strategy/cnn_w_diffusion.json",
                        help="Path to the configuration file of the solver strategy")

    parser.add_argument("--seed", type=int, default=69,
                        help="Seed to use for the experiment. -1 to run the experiment with seeds 42, 69, 1714")
    parser.add_argument("--cuda", type=int, default=0,
                        help="Select zero-indexed cuda device. -1 to use CPU.")
    parser.add_argument("--output_dir", type=str,
                        default="results/continual_learning/",
                        help="Output directory for the results")
    parser.add_argument("--project_name", type=str, default="generative_distillation",
                        help="Name of the wandb project")
    parser.add_argument("--wandb", action="store_true", default=False,
                        help="Use wandb for logging")
    return parser.parse_args()


def get_benchmark(dataset: str):
    print("dataset:", dataset)

    if args.dataset == "mnms":
        benchmark = create_domain_incremental_benchmark()

    else:
        raise NotImplementedError(
            f"Dataset {dataset} not implemented")
    
    return benchmark


def get_generator_strategy(
        generator_type: str, 
        model_config, 
        strategy_config, 
        loggers, 
        device, 
        generation_steps: int = 20, 
        eta: float = 0.0, 
        lambd: float = 1.0, 
        checkpoint_plugin=None,
        kld_clf_path: str = "weights/cnn_fmnist/",
        ):

    print("generator_type:", generator_type)

    plugins = []
    if checkpoint_plugin is not None:
        plugins.append(checkpoint_plugin)

    if generator_type == "diffusion":
        generator_model = UNet2DModel(
            sample_size=model_config.model.input_size,
            in_channels=model_config.model.in_channels,
            out_channels=model_config.model.out_channels,
            layers_per_block=model_config.model.layers_per_block,
            block_out_channels=model_config.model.block_out_channels,
            norm_num_groups=model_config.model.norm_num_groups,
            down_block_types=model_config.model.down_block_types,
            up_block_types=model_config.model.up_block_types,
        )

        noise_scheduler = DDIMScheduler(
            num_train_timesteps=model_config.scheduler.train_timesteps)

        wrap_in_pipeline(generator_model, noise_scheduler,
                         DDIMPipeline, generation_steps, eta, def_output_type="torch_raw")

        gen_eval_plugin = EvaluationPlugin(
            loss_metrics(
                minibatch=True,
                epoch=True,
                epoch_running=True,
                experience=True,
                stream=True,
            ),
            replay_loss_metrics(
                minibatch=True,
                epoch=True,
                epoch_running=True,
                experience=True,
                stream=True,
            ),
            data_loss_metrics(
                minibatch=True,
                epoch=True,
                epoch_running=True,
                experience=True,
                stream=True,
            ),
            DiffusionMetricsMetric(device=device, weights_path=kld_clf_path),
            loggers=loggers,
        )

        if strategy_config.strategy == "partial_generation_distillation":
            generator_strategy = PartialGenerationDistillationDiffusionTraining(
                strategy_config.teacher_steps,
                strategy_config.teacher_eta,
                model=generator_model,
                scheduler=noise_scheduler,
                optimizer=torch.optim.Adam(generator_model.parameters(),
                                lr=model_config.optimizer.lr),
                train_mb_size=strategy_config.train_batch_size,
                train_epochs=strategy_config.epochs,
                eval_mb_size=strategy_config.eval_batch_size,
                device=device,
                plugins=plugins,
                evaluator=gen_eval_plugin,
                train_timesteps=model_config.scheduler.train_timesteps,
                lambd=lambd,
                replay_start_timestep=strategy_config.replay_start_timestep,
                weight_replay_loss=strategy_config.weight_replay_loss,
            )


        elif strategy_config.strategy == "dsa_gr":
            generator_strategy = DSAGRDiffusionTraining(
                strategy_config.teacher_steps,
                strategy_config.teacher_eta,
                model=generator_model,
                scheduler=noise_scheduler,
                optimizer=torch.optim.Adam(
                    generator_model.parameters(),
                    lr=model_config.optimizer.lr,
                ),
                train_mb_size=strategy_config.train_batch_size,
                train_epochs=strategy_config.epochs,
                eval_mb_size=strategy_config.eval_batch_size,
                device=device,
                plugins=plugins,
                evaluator=gen_eval_plugin,
                train_timesteps=model_config.scheduler.train_timesteps,
                lambd=lambd,
                replay_start_timestep=strategy_config.replay_start_timestep,
                weight_replay_loss=strategy_config.weight_replay_loss,

                # DSA-GR specific
                lambda_con=getattr(strategy_config, "lambda_con", 0.1),
                vgg_layer=getattr(strategy_config, "vgg_layer", "relu3_3"),
                style_input_range=getattr(
                    strategy_config,
                    "style_input_range",
                    "minus_one_one",
                ),
                style_pretrained=getattr(strategy_config, "style_pretrained", True),
            )
        else:
            raise NotImplementedError(
                f"Strategy {strategy_config.strategy} not implemented")
    else:
        raise NotImplementedError(
            f"Generator type {generator_type} not implemented")

    return generator_strategy


def get_solver_strategy(solver_type: str, model_config, strategy_config, generator_strategy, loggers, device, checkpoint_plugin=None):
    if solver_type == "mlp":
        model = SimpleMLP(
            input_size=model_config.model.input_size *
            model_config.model.input_size * model_config.model.channels,
            num_classes=model_config.model.n_classes
        )

    elif solver_type == "cnn":
        model = SimpleCNN(
            n_channels=model_config.model.channels,
            num_classes=model_config.model.n_classes
        )

    else:
        raise NotImplementedError(
            f"Solver type {solver_type} not implemented")

    plugins = []
    if checkpoint_plugin is not None:
        plugins.append(checkpoint_plugin)

    eval_plugin = EvaluationPlugin(
        accuracy_metrics(
            minibatch=True,
            epoch=True,
            epoch_running=True,
            experience=True,
            stream=True,
            trained_experience=True,
        ),
        forgetting_metrics(experience=True, stream=True),
        loggers=loggers,
    )

    # CREATE THE STRATEGY INSTANCE (GenerativeReplay)
    if "strategy" in strategy_config and strategy_config.strategy == "naive":
        cl_strategy = Naive(
            model,
            torch.optim.Adam(model.parameters(), lr=model_config.optimizer.lr),
            CrossEntropyLoss(),
            train_mb_size=strategy_config.train_batch_size,
            train_epochs=strategy_config.epochs,
            eval_mb_size=strategy_config.eval_batch_size,
            device=device,
            evaluator=eval_plugin,
        )

    else:
        assert generator_strategy is not None
        cl_strategy = WeightedSoftGenerativeReplay(
            model,
            torch.optim.Adam(model.parameters(), lr=model_config.optimizer.lr),
            CrossEntropyLoss(),

            # Caution: the batch size is doubled because of the replay
            train_mb_size=strategy_config.train_batch_size,
            train_epochs=strategy_config.epochs,
            eval_mb_size=strategy_config.eval_batch_size,
            device=device,
            plugins=plugins,
            evaluator=eval_plugin,
            generator_strategy=generator_strategy,
            increasing_replay_size=strategy_config.increasing_replay_size,
            replay_size=strategy_config.replay_size,
        )

    return cl_strategy


def run_experiment(args, seed: int, device: torch.device):
    # --- SEEDING
    RNGManager.set_random_seeds(seed)
    torch.backends.cudnn.deterministic = True
    
    run_name = "gr"

    if args.generator_type is not None and args.generator_type != "None":
        generator_config = get_configuration(args.generator_config_path)
        generator_strategy_config = get_configuration(args.generator_strategy_config_path)
        run_name += f"_{args.generator_type}_{generator_strategy_config.strategy}_steps_{args.generation_steps}_lambd_{args.lambd}"
    else: 
        generator_config = None
        generator_strategy_config = None

    if args.solver_type is not None and args.solver_type != "None":
        solver_config = get_configuration(args.solver_config_path)
        solver_strategy_config = get_configuration(args.solver_strategy_config_path)
        run_name += f"_{args.solver_type}"
        if "strategy" in solver_strategy_config:
            run_name += f"_{solver_strategy_config.strategy}"
    else:
        solver_config = None
        solver_strategy_config = None
    
    run_name += f"/{seed}"

    output_dir = os.path.join(args.output_dir, args.dataset, run_name)
    log_dir = os.path.join(output_dir, "logs")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "log.txt")

    if os.path.exists(os.path.join(output_dir, "completed.txt")):
        print(f"Experiment with seed {seed} already completed")
        return
    
    # --- BENCHMARK CREATION
    image_size = args.image_size
    benchmark = get_benchmark(args.dataset)

    # --- LOGGER CREATION
    loggers = []
    
    loggers.append(TextLogger(open(log_file, "a")))
    loggers.append(CSVLogger(log_dir))

    if args.wandb:
        all_configs = {
            "args": vars(args),
            "generator_config": generator_config,
            "generator_strategy_config": generator_strategy_config,
            "solver_config": solver_config,
            "solver_strategy_config": solver_strategy_config,
        }
        loggers.append(WandBLogger(
            project_name=args.project_name,
            run_name=run_name,
            config=all_configs,
        ))

    print("check_point:", os.path.join(output_dir, "checkpoints"))

    # load the pretrain checkpoint
    checkpoint_plugin = CheckpointPlugin(
        FileSystemCheckpointStorage(
            directory=os.path.join(output_dir, "checkpoints"),
        ),
        map_location=device
    )

    strategy, initial_exp = checkpoint_plugin.load_checkpoint_if_exists()
    print("strategy:", strategy)
    print("initial_exp:", initial_exp)

    if initial_exp > 4:
        print(f"Experiment with seed {seed} already completed")
        return

    if strategy is not None:
        if hasattr(strategy, "generator_strategy"):
            generator_strategy = strategy.generator_strategy
        else:
            generator_strategy = None
    else:
        if args.generator_type is None or args.generator_type == "None":
            generator_strategy = None  
        else:
            print("generator_strategy:", args.generator_type)

            # diffusion
            generator_strategy = get_generator_strategy(
                args.generator_type,
                generator_config,
                generator_strategy_config,
                loggers,
                device,
                generation_steps=args.generation_steps,
                eta=args.eta,
                checkpoint_plugin=checkpoint_plugin if args.solver_type is None or args.solver_type == "None" else None,
                lambd=args.lambd,
                kld_clf_path=args.kld_clf_path,
            )

        if args.solver_type is None or args.solver_type == "None":
            strategy = generator_strategy
        else:
            strategy = get_solver_strategy(
            args.solver_type,
            solver_config,
            solver_strategy_config,
            generator_strategy,
            loggers,
            device,
            checkpoint_plugin=checkpoint_plugin,
        )      

        assert strategy is not None 

    n_samples = 100
    for experience in benchmark.train_stream[initial_exp:]:
        strategy.train(experience)

        if args.solver_type is not None and args.solver_type != "None" and generator_strategy is not None:
            generator_strategy.eval(benchmark.test_stream)

        strategy.eval(benchmark.test_stream)

        if generator_strategy is not None:
            generate_diffusion_samples(output_dir, n_samples, experience.current_experience,
                            generator_strategy.model, seed=args.seed, generation_steps=args.generation_steps, eta=args.eta)

    with open(os.path.join(output_dir, "completed.txt"), "w") as f: f.write(":)")


def main(args):
    device = torch.device(
        f"cuda:{args.cuda}"
        if torch.cuda.is_available() and args.cuda >= 0
        else "cpu"
    )

    if args.seed != -1:
        run_experiment(args, args.seed, device)
    else:
        assert not args.wandb, "wandb logging is not supported for multiple seeds"
        for seed in [42, 69, 1714]:
            run_experiment(args, seed, device)


if __name__ == "__main__":
    args = __parse_args()
    main(args)
