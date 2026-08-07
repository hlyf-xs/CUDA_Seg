import torch
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from tqdm import tqdm
import cv2
from sklearn.metrics import confusion_matrix, classification_report
import json
from datetime import datetime
import h5py

from dataset import BaseDataSets
from swin_transformer_encoder_segment import SwinSegNet
from utils_mnms_deep import SegmentationMetrics


class TestBaseDataSets(BaseDataSets):

    def __init__(self, base_dir, split='test', transform=None, domain_id=0, target_size=(128, 128)):
        super().__init__(base_dir, split, transform, domain_id, target_size)

    def __getitem__(self, idx):
        sample = super().__getitem__(idx)

        image_name = os.path.basename(self.sample_list[idx]).replace('.h5', '')

        if isinstance(sample, dict):
            sample['filename'] = image_name
            sample['index'] = idx
        else:
            image, label = sample
            sample = {
                'image': image,
                'label': label,
                'filename': image_name,
                'index': idx
            }

        return sample


class CompleteSaver:

    def __init__(self, results_dir):
        self.results_dir = results_dir
        self.h5_predictions_dir = os.path.join(results_dir, 'h5_predictions')
        self.h5_ground_truths_dir = os.path.join(results_dir, 'h5_ground_truths')
        self.original_images_dir = os.path.join(results_dir, 'original_images')

        os.makedirs(self.h5_predictions_dir, exist_ok=True)
        os.makedirs(self.h5_ground_truths_dir, exist_ok=True)
        os.makedirs(self.original_images_dir, exist_ok=True)

    def save_prediction(self, filename, prediction, domain_name, metrics=None):
        domain_dir = os.path.join(self.h5_predictions_dir, domain_name)
        os.makedirs(domain_dir, exist_ok=True)

        h5_path = os.path.join(domain_dir, f"{filename}.h5")

        try:
            with h5py.File(h5_path, 'w') as f:
                f.create_dataset('prediction', data=prediction.cpu().numpy().astype(np.uint8), compression='gzip')

                f.attrs['filename'] = filename
                f.attrs['domain'] = domain_name
                f.attrs['prediction_shape'] = str(prediction.shape)
                f.attrs['save_timestamp'] = datetime.now().isoformat()

                if metrics:
                    for key, value in metrics.items():
                        if isinstance(value, (int, float)) and not np.isnan(value) and not np.isinf(value):
                            f.attrs[f'metric_{key}'] = float(value)

        except Exception as e:
            print(f"Warning: Failed to save H5 prediction {h5_path}: {e}")

    def save_ground_truth(self, filename, ground_truth, domain_name):
        domain_dir = os.path.join(self.h5_ground_truths_dir, domain_name)
        os.makedirs(domain_dir, exist_ok=True)

        h5_path = os.path.join(domain_dir, f"{filename}.h5")

        try:
            with h5py.File(h5_path, 'w') as f:
                f.create_dataset('ground_truth', data=ground_truth.cpu().numpy().astype(np.uint8), compression='gzip')

                f.attrs['filename'] = filename
                f.attrs['domain'] = domain_name
                f.attrs['ground_truth_shape'] = str(ground_truth.shape)
                f.attrs['save_timestamp'] = datetime.now().isoformat()

        except Exception as e:
            print(f"Warning: Failed to save H5 ground truth {h5_path}: {e}")

    def save_original_image(self, filename, image, domain_name):
        domain_dir = os.path.join(self.original_images_dir, domain_name)
        os.makedirs(domain_dir, exist_ok=True)

        png_path = os.path.join(domain_dir, f"{filename}.png")

        try:
            if image.dim() == 3:
                img_np = image.squeeze().cpu().numpy()
            else:
                img_np = image.cpu().numpy()

            if img_np.max() <= 1.0:
                img_np = (img_np * 255).astype(np.uint8)
            else:
                img_np = img_np.astype(np.uint8)

            cv2.imwrite(png_path, img_np)

        except Exception as e:
            print(f"Warning: Failed to save original image {png_path}: {e}")

    def create_index_files(self, domain_name, sample_list):
        timestamp = datetime.now().isoformat()

        pred_index_path = os.path.join(self.h5_predictions_dir, f"{domain_name}_index.txt")
        self._write_index_file(pred_index_path, domain_name, sample_list, "H5 Predictions", timestamp)

        gt_index_path = os.path.join(self.h5_ground_truths_dir, f"{domain_name}_index.txt")
        self._write_index_file(gt_index_path, domain_name, sample_list, "H5 Ground Truths", timestamp)

        img_index_path = os.path.join(self.original_images_dir, f"{domain_name}_index.txt")
        self._write_index_file(img_index_path, domain_name, sample_list, "Original Images (PNG)", timestamp)

    def _write_index_file(self, file_path, domain_name, sample_list, file_type, timestamp):
        try:
            with open(file_path, 'w') as f:
                f.write(f"Domain: {domain_name}\n")
                f.write(f"File Type: {file_type}\n")
                f.write(f"Total samples: {len(sample_list)}\n")
                f.write(f"Created: {timestamp}\n")
                f.write("-" * 50 + "\n")
                for filename in sorted(sample_list):
                    ext = ".h5" if "H5" in file_type else ".png"
                    f.write(f"{filename}{ext}\n")

        except Exception as e:
            print(f"Warning: Failed to save index file {file_path}: {e}")


class TestConfig:

    def __init__(self):
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.batch_size = 16
        self.img_size = 128
        self.target_size = (128, 128)
        self.save_results = True
        self.save_visualizations = True
        self.save_h5_predictions = True
        self.save_h5_ground_truths = True
        self.save_original_images = True
        self.save_all_visualizations = True
        self.compute_detailed_metrics = True

        self.test_domains = [
            {
                'domain_id': 0,
                'name': 'Source_Domain',
                'test_data_dir': './datasets/mnms_dataset/mnms_training_slices_VendorA_test/',
                'classes': [0, 1, 2, 3],
                'class_names': ['background', 'class1', 'class2', 'class3']
            },
            {
                'domain_id': 1,
                'name': 'Target_Domain_1',
                'test_data_dir': './datasets/mnms_dataset/mnms_training_slices_VendorB_test/',
                'classes': [0, 1, 2, 3],
                'class_names': ['background', 'class1', 'class2', 'class3']
            },
            {
                'domain_id': 2,
                'name': 'Target_Domain_2',
                'test_data_dir': './datasets/mnms_dataset/mnms_training_slices_VendorD_test/',
                'classes': [0, 1, 2, 3],
                'class_names': ['background', 'class1', 'class2', 'class3']
            }
        ]

        model_name = "continual_learning_mnms"
        self.checkpoint_paths = {
            0: './experiments/' + model_name + '/checkpoints/domain_0/checkpoint_domain_0_final.pth',
            1: './experiments/' + model_name + '/checkpoints/domain_1/checkpoint_domain_1_final.pth',
            2: './experiments/' + model_name + '/checkpoints/domain_2/checkpoint_domain_2_final.pth'
        }

        self.results_dir = './test_results'
        self.create_results_dir()

    def create_results_dir(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.results_dir = f'./test_results/test_{timestamp}'
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(os.path.join(self.results_dir, 'visualizations'), exist_ok=True)
        os.makedirs(os.path.join(self.results_dir, 'metrics'), exist_ok=True)
        os.makedirs(os.path.join(self.results_dir, 'predictions'), exist_ok=True)

        if self.save_h5_predictions:
            os.makedirs(os.path.join(self.results_dir, 'h5_predictions'), exist_ok=True)
        if self.save_h5_ground_truths:
            os.makedirs(os.path.join(self.results_dir, 'h5_ground_truths'), exist_ok=True)
        if self.save_original_images:
            os.makedirs(os.path.join(self.results_dir, 'original_images'), exist_ok=True)

        print(f"Results will be saved to: {self.results_dir}")


class DynamicClassMapper:

    def __init__(self):
        self.domain_class_maps = {}
        self.global_classes = set()
        self.class_weights = {}
        self.max_classes = 0

    def register_domain(self, domain_id, domain_classes, class_names=None):
        self.domain_class_maps[domain_id] = {
            'classes': domain_classes,
            'class_names': class_names or [f"class_{i}" for i in domain_classes],
            'num_classes': len(domain_classes)
        }
        self.global_classes.update(domain_classes)
        self.max_classes = max(self.max_classes, max(domain_classes) + 1)

        for cls in domain_classes:
            if cls not in self.class_weights:
                self.class_weights[cls] = 1.0

    def get_max_classes(self):
        return self.max_classes


class TestVisualizer:
    def __init__(self, config):
        self.config = config
        self.colors = [
            [0, 0, 0],
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
        ]

    def create_colored_mask(self, mask):
        colored_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
        for class_id, color in enumerate(self.colors):
            colored_mask[mask == class_id] = color
        return colored_mask

    def save_prediction_comparison(self, image, pred, target, domain_name, filename, metrics=None):
        domain_vis_dir = os.path.join(self.config.results_dir, 'visualizations', domain_name)
        os.makedirs(domain_vis_dir, exist_ok=True)

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        if image.dim() == 3:
            img_np = image.squeeze().cpu().numpy()
        else:
            img_np = image.cpu().numpy()

        axes[0, 0].imshow(img_np, cmap='gray')
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')

        target_np = target.cpu().numpy()
        target_colored = self.create_colored_mask(target_np)
        axes[0, 1].imshow(target_colored)
        axes[0, 1].set_title('Ground Truth')
        axes[0, 1].axis('off')

        pred_np = pred.cpu().numpy()
        pred_colored = self.create_colored_mask(pred_np)
        axes[0, 2].imshow(pred_colored)
        axes[0, 2].set_title('Prediction')
        axes[0, 2].axis('off')

        overlay_gt = img_np.copy()
        if overlay_gt.ndim == 2:
            overlay_gt = np.stack([overlay_gt] * 3, axis=-1)
        if overlay_gt.max() <= 1:
            overlay_gt = (overlay_gt * 255).astype(np.uint8)
        mask_gt = target_np > 0
        if np.any(mask_gt):
            overlay_gt[mask_gt] = overlay_gt[mask_gt] * 0.7 + target_colored[mask_gt] * 0.3
        axes[1, 0].imshow(overlay_gt)
        axes[1, 0].set_title('Image + Ground Truth')
        axes[1, 0].axis('off')

        overlay_pred = img_np.copy()
        if overlay_pred.ndim == 2:
            overlay_pred = np.stack([overlay_pred] * 3, axis=-1)

        if overlay_pred.max() <= 1:
            overlay_pred = (overlay_pred * 255).astype(np.uint8)

        mask_pred = pred_np > 0
        if np.any(mask_pred):
            overlay_pred[mask_pred] = overlay_pred[mask_pred] * 0.7 + pred_colored[mask_pred] * 0.3
        axes[1, 1].imshow(overlay_pred)
        axes[1, 1].set_title('Image + Prediction')
        axes[1, 1].axis('off')

        error_mask = (pred_np != target_np) & (target_np > 0)
        error_img = np.zeros_like(target_colored)
        error_img[error_mask] = [255, 255, 0]
        correct_mask = target_np > 0
        if np.any(correct_mask):
            error_img[correct_mask] = error_img[correct_mask] * 0.5 + target_colored[correct_mask] * 0.5
        axes[1, 2].imshow(error_img)
        axes[1, 2].set_title('Error Map (Yellow=Error)')
        axes[1, 2].axis('off')

        if metrics:
            info_text = f"Domain: {domain_name}\nFile: {filename}\n"
            for key, value in metrics.items():
                if isinstance(value, float):
                    info_text += f"{key}: {value:.4f}\n"
            plt.figtext(0.02, 0.02, info_text, fontsize=8, verticalalignment='bottom')

        plt.tight_layout()

        save_path = os.path.join(domain_vis_dir, f'{filename}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

    def plot_metrics_comparison(self, all_results, save_path):
        metrics_to_plot = ['mean_dice', 'mean_iou', 'mean_sensitivity', 'mean_specificity']

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()

        domains = list(all_results.keys())

        for i, metric in enumerate(metrics_to_plot):
            values = []
            errors = []

            for domain in domains:
                if metric in all_results[domain]:
                    values.append(all_results[domain][metric]['mean'])
                    errors.append(all_results[domain][metric]['std'])
                else:
                    values.append(0)
                    errors.append(0)

            bars = axes[i].bar(domains, values, yerr=errors, capsize=5, alpha=0.7)
            axes[i].set_title(f'{metric.replace("_", " ").title()}')
            axes[i].set_ylabel('Score')
            axes[i].set_ylim(0, 1)

            for bar, value in zip(bars, values):
                axes[i].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                             f'{value:.3f}', ha='center', va='bottom')

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

    def plot_confusion_matrix(self, cm, class_names, domain_name, save_path):
        plt.figure(figsize=(10, 8))

        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        sns.heatmap(cm_normalized, annot=True, fmt='.3f', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names)

        plt.title(f'Confusion Matrix - {domain_name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()


class ModelTester:

    def __init__(self, config):
        self.config = config
        self.class_mapper = DynamicClassMapper()
        self.metrics_calculator = None
        self.visualizer = TestVisualizer(config)

        need_complete_saver = (config.save_h5_predictions or
                               config.save_h5_ground_truths or
                               config.save_original_images)
        self.complete_saver = CompleteSaver(config.results_dir) if need_complete_saver else None

        for domain_config in config.test_domains:
            self.class_mapper.register_domain(
                domain_config['domain_id'],
                domain_config['classes'],
                domain_config['class_names']
            )

        self.metrics_calculator = SegmentationMetrics(
            self.class_mapper, ignore_index=0
        )

        print(f"Initialized tester with {self.class_mapper.get_max_classes()} classes")

    def load_model(self, checkpoint_path):
        model = SwinSegNet(
            img_size=self.config.img_size,
            patch_size=4,
            in_chans=1,
            num_classes=self.class_mapper.get_max_classes(),
            embed_dim=96,
            depths=[2, 2, 6, 2],
            num_heads=[3, 6, 12, 24],
            window_size=8,
            drop_rate=0.1,
            attn_drop_rate=0.1,
            drop_path_rate=0.2,
            deep_supervision=False,
            use_attention=True,
            use_aspp=True,
            use_multiscale_fusion=False
        ).to(self.config.device)

        # 加载权重
        checkpoint = torch.load(checkpoint_path, map_location=self.config.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        return model

    def create_test_loader(self, domain_config):
        try:
            dataset = TestBaseDataSets(
                base_dir=domain_config['test_data_dir'],
                split='test',
                transform=None,
                domain_id=domain_config['domain_id'],
                target_size=self.config.target_size
            )

            loader = DataLoader(
                dataset,
                batch_size=self.config.batch_size,
                shuffle=False,
                num_workers=2,
                pin_memory=True,
                drop_last=False
            )

            return loader, len(dataset)

        except Exception as e:
            print(f"Error creating test loader for {domain_config['name']}: {e}")
            return None, 0

    def process_batch(self, batch):
        data = batch['image']
        target = batch['label']

        data = data.to(self.config.device)
        target = target.to(self.config.device)

        if data.dim() == 3:
            data = data.unsqueeze(1)

        if target.dim() == 3:
            target = target.squeeze()

        return data, target, batch

    def test_single_domain(self, model, domain_config, save_samples=True, save_complete=None):

        if save_complete is None:
            save_complete = (self.config.save_h5_predictions or
                             self.config.save_h5_ground_truths or
                             self.config.save_original_images)

        test_loader, dataset_size = self.create_test_loader(domain_config)
        if test_loader is None:
            return None

        all_predictions = []
        all_targets = []
        all_metrics = []
        sample_count = 0
        saved_filenames = []
        visualization_count = 0

        num_classes = len(domain_config['classes'])
        confusion_mat = np.zeros((num_classes, num_classes), dtype=np.int64)

        model.eval()
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(test_loader, desc=f"Testing {domain_config['name']}")):
                data, target, batch_info = self.process_batch(batch)

                output = model(data, encoder_only=False, return_aux=False)
                predictions = output.argmax(dim=1)

                for i in range(data.size(0)):
                    sample_pred = predictions[i]
                    sample_target = target[i]
                    sample_image = data[i]
                    filename = batch_info['filename'][i]

                    valid_pixels = (sample_target >= 0) & (sample_target < num_classes)
                    if valid_pixels.sum() == 0:
                        continue

                    metrics = None
                    if self.config.compute_detailed_metrics:
                        metrics = self.metrics_calculator.compute_metrics(
                            sample_pred, sample_target, domain_config['domain_id']
                        )
                        all_metrics.append(metrics)

                    valid_pred = sample_pred[valid_pixels].cpu().numpy()
                    valid_target = sample_target[valid_pixels].cpu().numpy()

                    valid_pred = np.clip(valid_pred, 0, num_classes - 1)
                    valid_target = np.clip(valid_target, 0, num_classes - 1)

                    sample_cm = confusion_matrix(
                        valid_target, valid_pred,
                        labels=list(range(num_classes))
                    )
                    confusion_mat += sample_cm

                    if save_complete and self.complete_saver:
                        if self.config.save_h5_predictions:
                            self.complete_saver.save_prediction(
                                filename, sample_pred, domain_config['name'], metrics
                            )

                        if self.config.save_h5_ground_truths:
                            self.complete_saver.save_ground_truth(
                                filename, sample_target, domain_config['name']
                            )

                        if self.config.save_original_images:
                            self.complete_saver.save_original_image(
                                filename, sample_image, domain_config['name']
                            )

                        saved_filenames.append(filename)

                    if save_samples and self.config.save_visualizations:
                        if self.config.save_all_visualizations:
                            self.visualizer.save_prediction_comparison(
                                sample_image, sample_pred, sample_target,
                                domain_config['name'], filename, metrics
                            )
                            visualization_count += 1

                        elif visualization_count < 20:
                            self.visualizer.save_prediction_comparison(
                                sample_image, sample_pred, sample_target,
                                domain_config['name'], filename, metrics
                            )
                            visualization_count += 1

                    all_predictions.extend(valid_pred)
                    all_targets.extend(valid_target)
                    sample_count += 1

        print(f"Processed {sample_count} valid samples")

        if save_complete and self.complete_saver and saved_filenames:
            self.complete_saver.create_index_files(domain_config['name'], saved_filenames)

            save_info = []
            if self.config.save_h5_predictions:
                save_info.append("H5 predictions")
            if self.config.save_h5_ground_truths:
                save_info.append("H5 ground truths")
            if self.config.save_original_images:
                save_info.append("original images (PNG)")

            print(f"Saved {len(saved_filenames)} files each for: {', '.join(save_info)}")

        if self.config.save_visualizations:
            if self.config.save_all_visualizations:
                print(f"Saved {visualization_count} visualization files")
            else:
                print(f"Saved {min(visualization_count, 20)} visualization files")

        results = {}
        if all_metrics:
            metric_keys = all_metrics[0].keys()
            for key in metric_keys:
                if 'hd' in key:
                    values = [m[key] for m in all_metrics if m[key] != float('inf')]
                    if values:
                        results[key] = {
                            'mean': np.mean(values),
                            'std': np.std(values),
                            'median': np.median(values)
                        }
                    else:
                        results[key] = {'mean': float('inf'), 'std': 0, 'median': float('inf')}
                else:
                    values = [m[key] for m in all_metrics]
                    results[key] = {
                        'mean': np.mean(values),
                        'std': np.std(values),
                        'median': np.median(values)
                    }

        cm_save_path = os.path.join(
            self.config.results_dir, 'metrics',
            f'confusion_matrix_{domain_config["name"]}.png'
        )
        self.visualizer.plot_confusion_matrix(
            confusion_mat, domain_config['class_names'],
            domain_config['name'], cm_save_path
        )

        if all_predictions and all_targets:
            class_report = classification_report(
                all_targets, all_predictions,
                target_names=domain_config['class_names'],
                output_dict=True, zero_division=0
            )
            results['classification_report'] = class_report

        results['confusion_matrix'] = confusion_mat.tolist()
        results['sample_count'] = sample_count
        results['dataset_size'] = dataset_size

        return results

    def run_comprehensive_test(self):
        all_results = {}

        for domain_config in self.config.test_domains:
            domain_id = domain_config['domain_id']

            if domain_id not in self.config.checkpoint_paths:
                print(f"Warning: No checkpoint found for domain {domain_id}")
                continue

            checkpoint_path = self.config.checkpoint_paths[domain_id]
            if not os.path.exists(checkpoint_path):
                print(f"Warning: Checkpoint file not found: {checkpoint_path}")
                continue

            try:
                model = self.load_model(checkpoint_path)
            except Exception as e:
                print(f"Error loading model for domain {domain_id}: {e}")
                continue

            results = self.test_single_domain(model, domain_config, save_samples=True, save_complete=True)
            if results:
                all_results[domain_config['name']] = results
                self.print_domain_results(domain_config['name'], results)

            if domain_id > 0:
                print(f"\n--- Forgetting Analysis for Domain {domain_id} ---")
                for prev_domain_config in self.config.test_domains[:domain_id]:
                    prev_results = self.test_single_domain(
                        model, prev_domain_config, save_samples=False, save_complete=False
                    )

                    if prev_results:
                        key = f"{prev_domain_config['name']}_after_{domain_config['name']}"
                        all_results[key] = prev_results
                        self.print_domain_results(key, prev_results, brief=True)

            del model
            torch.cuda.empty_cache()

        self.save_comprehensive_results(all_results)
        self.create_summary_visualizations(all_results)

        return all_results

    def print_domain_results(self, domain_name, results, brief=False):
        if not brief:
            key_metrics = ['mean_dice', 'mean_iou', 'mean_sensitivity', 'mean_specificity']
            for metric in key_metrics:
                if metric in results:
                    mean_val = results[metric]['mean']
                    std_val = results[metric]['std']
                    print(f"{metric.replace('_', ' ').title()}: {mean_val:.4f} ± {std_val:.4f}")
        else:
            if 'mean_dice' in results:
                print(f"Mean Dice: {results['mean_dice']['mean']:.4f}")

    def save_comprehensive_results(self, all_results):
        results_json_path = os.path.join(self.config.results_dir, 'detailed_results.json')

        json_results = {}
        for domain, results in all_results.items():
            json_results[domain] = {}
            for key, value in results.items():
                if isinstance(value, np.ndarray):
                    json_results[domain][key] = value.tolist()
                elif isinstance(value, dict) and 'mean' in value:
                    json_results[domain][key] = {
                        'mean': float(value['mean']) if not np.isinf(value['mean']) else None,
                        'std': float(value['std']),
                        'median': float(value['median']) if not np.isinf(value['median']) else None
                    }
                else:
                    json_results[domain][key] = value

        with open(results_json_path, 'w') as f:
            json.dump(json_results, f, indent=2)

        print(f"Detailed results saved to: {results_json_path}")

        summary_path = os.path.join(self.config.results_dir, 'test_summary.txt')
        with open(summary_path, 'w') as f:
            f.write("Model Testing Summary Report\n")
            f.write("=" * 50 + "\n")
            f.write(f"Test Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Device: {self.config.device}\n")
            f.write(f"Batch Size: {self.config.batch_size}\n")
            f.write(f"Save All Visualizations: {self.config.save_all_visualizations}\n")
            f.write(f"Save H5 Predictions: {self.config.save_h5_predictions}\n")
            f.write(f"Save H5 Ground Truths: {self.config.save_h5_ground_truths}\n")
            f.write(f"Save Original Images: {self.config.save_original_images}\n\n")

            for domain_name, results in all_results.items():
                f.write(f"\n{domain_name}:\n")
                f.write("-" * 30 + "\n")
                f.write(f"Samples: {results.get('sample_count', 0)}\n")

                key_metrics = ['mean_dice', 'mean_iou', 'mean_sensitivity', 'mean_specificity']
                for metric in key_metrics:
                    if metric in results:
                        mean_val = results[metric]['mean']
                        std_val = results[metric]['std']
                        f.write(f"{metric.replace('_', ' ').title()}: {mean_val:.4f} ± {std_val:.4f}\n")

        print(f"Summary report saved to: {summary_path}")

    def create_summary_visualizations(self, all_results):
        main_results = {k: v for k, v in all_results.items()
                        if not '_after_' in k}

        if len(main_results) > 1:
            comparison_path = os.path.join(
                self.config.results_dir, 'metrics', 'domain_comparison.png'
            )
            self.visualizer.plot_metrics_comparison(main_results, comparison_path)
            print(f"Domain comparison plot saved to: {comparison_path}")

        forgetting_results = {k: v for k, v in all_results.items() if '_after_' in k}

        if forgetting_results:
            self.create_forgetting_analysis(main_results, forgetting_results)

    def create_forgetting_analysis(self, main_results, forgetting_results):
        domains = list(main_results.keys())

        if len(domains) < 2:
            return

        fig, ax = plt.subplots(figsize=(12, 8))

        x_pos = np.arange(len(domains))
        width = 0.35

        original_scores = []
        after_scores = []

        for domain in domains:
            original_score = main_results[domain].get('mean_dice', {}).get('mean', 0)
            original_scores.append(original_score)

            after_score = original_score
            for key in forgetting_results:
                if domain in key and '_after_' in key:
                    after_score = forgetting_results[key].get('mean_dice', {}).get('mean', original_score)
                    break
            after_scores.append(after_score)

        bars1 = ax.bar(x_pos - width / 2, original_scores, width, label='Original Performance', alpha=0.8)
        bars2 = ax.bar(x_pos + width / 2, after_scores, width, label='After Learning New Domains', alpha=0.8)

        ax.set_xlabel('Domains')
        ax.set_ylabel('Mean Dice Score')
        ax.set_title('Catastrophic Forgetting Analysis')
        ax.set_xticks(x_pos)
        ax.set_xticklabels([d.replace('_', ' ') for d in domains])
        ax.legend()
        ax.set_ylim(0, 1)

        for bar in bars1:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom')

        for bar in bars2:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom')

        plt.tight_layout()
        forgetting_path = os.path.join(
            self.config.results_dir, 'metrics', 'forgetting_analysis.png'
        )
        plt.savefig(forgetting_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Forgetting analysis plot saved to: {forgetting_path}")


class CompleteDataLoader:

    def __init__(self, results_dir):
        self.results_dir = results_dir
        self.h5_predictions_dir = os.path.join(results_dir, 'h5_predictions')
        self.h5_ground_truths_dir = os.path.join(results_dir, 'h5_ground_truths')
        self.original_images_dir = os.path.join(results_dir, 'original_images')
        self.visualizations_dir = os.path.join(results_dir, 'visualizations')

    def load_prediction(self, domain_name, filename):
        h5_path = os.path.join(self.h5_predictions_dir, domain_name, f"{filename}.h5")

        if not os.path.exists(h5_path):
            raise FileNotFoundError(f"Prediction H5 file not found: {h5_path}")

        with h5py.File(h5_path, 'r') as f:
            prediction = f['prediction'][:]
            metadata = dict(f.attrs)

            metrics = {}
            for key, value in metadata.items():
                if key.startswith('metric_'):
                    metrics[key.replace('metric_', '')] = value

            result = {
                'prediction': prediction,
                'filename': metadata.get('filename', filename),
                'domain': metadata.get('domain', domain_name),
                'metrics': metrics,
                'metadata': metadata
            }

        return result

    def load_ground_truth(self, domain_name, filename):
        h5_path = os.path.join(self.h5_ground_truths_dir, domain_name, f"{filename}.h5")

        if not os.path.exists(h5_path):
            raise FileNotFoundError(f"Ground truth H5 file not found: {h5_path}")

        with h5py.File(h5_path, 'r') as f:
            ground_truth = f['ground_truth'][:]
            metadata = dict(f.attrs)

            result = {
                'ground_truth': ground_truth,
                'filename': metadata.get('filename', filename),
                'domain': metadata.get('domain', domain_name),
                'metadata': metadata
            }

        return result

    def load_original_image(self, domain_name, filename):
        png_path = os.path.join(self.original_images_dir, domain_name, f"{filename}.png")

        if not os.path.exists(png_path):
            raise FileNotFoundError(f"Original image PNG file not found: {png_path}")

        image = cv2.imread(png_path, cv2.IMREAD_GRAYSCALE)

        result = {
            'original_image': image,
            'filename': filename,
            'domain': domain_name,
            'file_path': png_path
        }

        return result

    def load_complete_sample(self, domain_name, filename):
        result = {
            'filename': filename,
            'domain': domain_name
        }

        try:
            pred_data = self.load_prediction(domain_name, filename)
            result.update(pred_data)
        except FileNotFoundError:
            result['prediction'] = None
            result['metrics'] = None

        try:
            gt_data = self.load_ground_truth(domain_name, filename)
            result['ground_truth'] = gt_data['ground_truth']
        except FileNotFoundError:
            result['ground_truth'] = None

        try:
            img_data = self.load_original_image(domain_name, filename)
            result['original_image'] = img_data['original_image']
        except FileNotFoundError:
            result['original_image'] = None

        vis_path = os.path.join(self.visualizations_dir, domain_name, f"{filename}.png")
        result['visualization_path'] = vis_path if os.path.exists(vis_path) else None

        return result

    def list_available_files(self, domain_name):
        files = set()

        pred_dir = os.path.join(self.h5_predictions_dir, domain_name)
        if os.path.exists(pred_dir):
            pred_files = [f.replace('.h5', '') for f in os.listdir(pred_dir) if f.endswith('.h5')]
            files.update(pred_files)

        gt_dir = os.path.join(self.h5_ground_truths_dir, domain_name)
        if os.path.exists(gt_dir):
            gt_files = [f.replace('.h5', '') for f in os.listdir(gt_dir) if f.endswith('.h5')]
            files.update(gt_files)

        img_dir = os.path.join(self.original_images_dir, domain_name)
        if os.path.exists(img_dir):
            img_files = [f.replace('.png', '') for f in os.listdir(img_dir) if f.endswith('.png')]
            files.update(img_files)

        return sorted(list(files))

    def list_available_domains(self):
        domains = set()

        for dir_path in [self.h5_predictions_dir, self.h5_ground_truths_dir,
                         self.original_images_dir, self.visualizations_dir]:
            if os.path.exists(dir_path):
                dirs = [d for d in os.listdir(dir_path) if os.path.isdir(os.path.join(dir_path, d))]
                domains.update(dirs)

        return sorted(list(domains))


def main():
    config = TestConfig()

    available_checkpoints = {}
    for domain_id, checkpoint_path in config.checkpoint_paths.items():
        if os.path.exists(checkpoint_path):
            available_checkpoints[domain_id] = checkpoint_path
            print(f"Domain {domain_id}: {checkpoint_path}")
        else:
            print(f"Domain {domain_id}: {checkpoint_path} (NOT FOUND)")

    config.checkpoint_paths = available_checkpoints

    tester = ModelTester(config)

    all_results = tester.run_comprehensive_test()

    for domain_name, results in all_results.items():
        if '_after_' not in domain_name:
            print(f"\n{domain_name}:")
            if 'mean_dice' in results:
                dice = results['mean_dice']['mean']
                print(f"  Mean Dice: {dice:.4f}")
            if 'mean_iou' in results:
                iou = results['mean_iou']['mean']
                print(f"  Mean IoU: {iou:.4f}")
            if 'sample_count' in results:
                print(f"  Samples: {results['sample_count']}")

    if any([config.save_h5_predictions, config.save_h5_ground_truths, config.save_original_images]):
        for domain_config in config.test_domains:
            if domain_config['domain_id'] in available_checkpoints:
                domain_name = domain_config['name']

                counts = []
                if config.save_h5_predictions:
                    pred_dir = os.path.join(config.results_dir, 'h5_predictions', domain_name)
                    if os.path.exists(pred_dir):
                        count = len([f for f in os.listdir(pred_dir) if f.endswith('.h5')])
                        counts.append(f"{count} predictions")

                if config.save_h5_ground_truths:
                    gt_dir = os.path.join(config.results_dir, 'h5_ground_truths', domain_name)
                    if os.path.exists(gt_dir):
                        count = len([f for f in os.listdir(gt_dir) if f.endswith('.h5')])
                        counts.append(f"{count} ground truths")

                if config.save_original_images:
                    img_dir = os.path.join(config.results_dir, 'original_images', domain_name)
                    if os.path.exists(img_dir):
                        count = len([f for f in os.listdir(img_dir) if f.endswith('.png')])
                        counts.append(f"{count} images")

                if counts:
                    print(f"  {domain_name}: {', '.join(counts)}")


if __name__ == '__main__':
    main()
