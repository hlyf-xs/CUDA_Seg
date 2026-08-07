import os
import argparse
import torch
import numpy as np
import random

from src.datasets.mnms import create_dataloader as create_mnms_dataloader
from src.common.diffusion_utils import wrap_in_pipeline
from src.pipelines.pipeline_ddim import DDIMPipeline
from src.standard_training.evaluators.generative_evaluator_myo import GenerativeModelEvaluator


def __parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--image_size", type=int, default=32,
                        help="Size of images to use for generation")

    parser.add_argument("--dataset", type=str, default="cs",
                        help="Dataset to use for generation")

    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to trained model")

    parser.add_argument("--generation_steps", type=int, default=10,
                        help="Number of steps for diffusion generation")
    parser.add_argument("--eta", type=float, default=0.5,
                        help="Eta for diffusion generation")

    parser.add_argument("--batch_size", type=int, default=128,
                        help="Batch size to use for generation")
    parser.add_argument("--num_samples", type=int, default=1000,
                        help="Number of samples to generate")

    parser.add_argument("--output_folder", type=str, default="./generated_samples",
                        help="Folder to save generated samples")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed for generation")

    return parser.parse_args()


def run_generation(args, device):
    # Create output folder
    os.makedirs(args.output_folder, exist_ok=True)

    # Setup dataset (for reference/comparison, optional)
    if args.dataset == "cs":
        data_root = "./dataset/cs_splits/preprocessed"
        image_path = f"{data_root}/labeled_VendorA_-1/images/"
        anno_path = None
        split_path = f"{data_root}/labeled_VendorA_-1/split.csv"
        csv_path = f"{data_root}/labeled_VendorA_-1/all_slides.csv"

        train_dataloader, test_dataloader = create_mnms_dataloader(
            batch_size=args.batch_size,
            image_path=image_path,
            anno_path=anno_path,
            split_path=split_path,
            csv_path=csv_path,
            normalize=True
        )
    else:
        raise NotImplementedError

    # Load trained model
    print(f"Loading model from: {args.model_path}")
    model_pipeline = DDIMPipeline.from_pretrained(args.model_path)
    model_pipeline.set_progress_bar_config(disable=False)
    model = model_pipeline.unet.to(device)

    # Wrap model for generation
    wrap_in_pipeline(model, model_pipeline.scheduler, DDIMPipeline,
                     args.generation_steps, args.eta)

    print("Number of parameters:", sum(p.numel() for p in model.parameters()))

    # Setup evaluator for generation
    evaluator = GenerativeModelEvaluator(
        device=device,
        save_images=args.num_samples,
        save_path=args.output_folder
    )

    # Generate samples
    print(f"Generating {args.num_samples} samples...")
    model.eval()

    # Generate samples using the evaluator
    evaluator.evaluate(
        model,
        test_dataloader,
        gensteps=args.generation_steps,
        compute_auc=False,
        fid_images=args.num_samples
    )

    print(f"Generation completed! Samples saved to: {args.output_folder}")


def main(args):
    # Set random seed
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        print(f"Random seed set to: {args.seed}")

    # Setup device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Run generation
    run_generation(args, device)


if __name__ == "__main__":
    args = __parse_args()
    main(args)