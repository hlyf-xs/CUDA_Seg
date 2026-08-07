import numpy as np
import torch
from medpy import metric
from scipy.ndimage import zoom
import torch.nn as nn
import SimpleITK as sitk
from scipy.spatial.distance import directed_hausdorff
import torch.nn.functional as F
import os
import datetime
from PIL import Image

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class DiceLoss(nn.Module):
    def __init__(self, n_classes):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i
            tensor_list.append(temp_prob.unsqueeze(1))
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target):
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss

        return loss

    def forward(self, inputs, target, weight=None, softmax=False):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        assert inputs.size() == target.size(), 'predict {} & target {} shape do not match'.format(inputs.size(), target.size())
        class_wise_dice = []
        loss = 0.0
        for i in range(0, self.n_classes):
            dice = self._dice_loss(inputs[:, i], target[:, i])
            class_wise_dice.append(1.0 - dice.item())
            loss += dice * weight[i]
        return loss / self.n_classes


def calculate_metric_percase(pred, gt):
    pred[pred > 0] = 1
    gt[gt > 0] = 1

    if pred.sum() > 0 and gt.sum() > 0:
        dice = metric.binary.dc(pred, gt)
        hd95 = metric.binary.hd95(pred, gt, voxelspacing=(0.7955, 0.7955, 10.0))
        return dice, hd95

    elif pred.sum() > 0 and gt.sum() == 0:
        return 1, 0
    else:
        return 0, 0


def test_single_volume(image, label, net, classes, patch_size=[256, 256], test_save_path=None, case=None, z_spacing=1, voxel_spacing=None):

    image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()

    if len(image.shape) == 3:
        prediction = np.zeros_like(label)

        for ind in range(image.shape[0]):
            slice = image[ind, :, :]
            x, y = slice.shape[0], slice.shape[1]

            if x != patch_size[0] or y != patch_size[1]:
                slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=3)  # previous using 0

            input = torch.from_numpy(slice).unsqueeze(0).unsqueeze(0).float().cuda()

            net.eval()

            with torch.no_grad():
                outputs, _ = net(input)
                out = torch.argmax(torch.softmax(outputs, dim=1), dim=1).squeeze(0)
                out = out.cpu().detach().numpy()
                if x != patch_size[0] or y != patch_size[1]:
                    pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
                else:
                    pred = out
                prediction[ind] = pred
    else:
        input = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).float().cuda()
        net.eval()
        with torch.no_grad():
            out = torch.argmax(torch.softmax(net(input), dim=1), dim=1).squeeze(0)
            prediction = out.cpu().detach().numpy()

    metric_list = []
    for i in range(1, classes):

        metric_list.append(calculate_metric_percase(prediction == i, label == i))

    if test_save_path is not None:
        img_itk = sitk.GetImageFromArray(image.astype(np.float32))
        prd_itk = sitk.GetImageFromArray(prediction.astype(np.float32))
        lab_itk = sitk.GetImageFromArray(label.astype(np.float32))

        voxel_spacing = tuple(float(x) for x in voxel_spacing)

        img_itk.SetSpacing(voxel_spacing)
        prd_itk.SetSpacing(voxel_spacing)
        lab_itk.SetSpacing(voxel_spacing)

        sitk.WriteImage(prd_itk, test_save_path + '/' + case + "_pred.nii.gz")
        sitk.WriteImage(img_itk, test_save_path + '/' + case + "_img.nii.gz")
        sitk.WriteImage(lab_itk, test_save_path + '/' + case + "_gt.nii.gz")

    return metric_list



class SegmentationMetrics:
    def __init__(self, class_mapper, ignore_index=0):
        self.class_mapper = class_mapper
        self.ignore_index = ignore_index

    def dice_coefficient(self, pred, target, class_id):
        """计算单个类别的 Dice 系数"""
        pred_mask = (pred == class_id)
        target_mask = (target == class_id)

        intersection = (pred_mask & target_mask).sum().float()
        union = pred_mask.sum().float() + target_mask.sum().float()

        if union == 0:
            return 1.0 if intersection == 0 else 0.0

        dice = (2.0 * intersection) / union
        return dice.item()

    def iou(self, pred, target, class_id):
        """计算单个类别的 IoU"""
        pred_mask = (pred == class_id)
        target_mask = (target == class_id)

        intersection = (pred_mask & target_mask).sum().float()
        union = (pred_mask | target_mask).sum().float()

        if union == 0:
            return 1.0 if intersection == 0 else 0.0

        iou = intersection / union
        return iou.item()

    def hausdorff_distance(self, pred, target, class_id):
        pred_mask = (pred == class_id).cpu().numpy()
        target_mask = (target == class_id).cpu().numpy()

        if pred_mask.sum() == 0 and target_mask.sum() == 0:
            return 0.0
        elif pred_mask.sum() == 0 or target_mask.sum() == 0:
            return float('inf')

        pred_points = np.argwhere(pred_mask)
        target_points = np.argwhere(target_mask)

        if len(pred_points) == 0 or len(target_points) == 0:
            return float('inf')

        try:
            hd1 = directed_hausdorff(pred_points, target_points)[0]
            hd2 = directed_hausdorff(target_points, pred_points)[0]
            return max(hd1, hd2)
        except:
            return float('inf')

    def compute_metrics(self, pred, target, domain_id):
        metrics = {}

        domain_classes = self.class_mapper.domain_class_maps[domain_id]['classes']

        for class_id in domain_classes:
            if class_id == 0:  # 跳过背景
                continue

            class_name = f"class_{class_id}"

            dice = self.dice_coefficient(pred, target, class_id)
            iou = self.iou(pred, target, class_id)
            hd = self.hausdorff_distance(pred, target, class_id)

            metrics[f"{class_name}_dice"] = dice
            metrics[f"{class_name}_iou"] = iou
            metrics[f"{class_name}_hd"] = hd

        valid_dice = [v for k, v in metrics.items() if 'dice' in k]
        valid_iou = [v for k, v in metrics.items() if 'iou' in k]
        valid_hd = [v for k, v in metrics.items() if 'hd' in k and v != float('inf')]

        metrics['mean_dice'] = np.mean(valid_dice) if valid_dice else 0.0
        metrics['mean_iou'] = np.mean(valid_iou) if valid_iou else 0.0
        metrics['mean_hd'] = np.mean(valid_hd) if valid_hd else float('inf')

        labeled_mask = target != self.ignore_index
        if labeled_mask.sum() > 0:
            pixel_acc = (pred[labeled_mask] == target[labeled_mask]).float().mean().item()
        else:
            pixel_acc = 0.0
        metrics['pixel_accuracy'] = pixel_acc

        return metrics


class KnowledgeDistillationLoss(nn.Module):
    def __init__(self, class_mapper, temperature=4.0, alpha=0.7, scale=0.01):
        super().__init__()
        self.class_mapper = class_mapper
        self.temperature = temperature
        self.alpha = alpha
        self.scale = scale

    def forward(self, student_logits, teacher_logits, student_domain, teacher_domain, target_labels=None):
        common_classes = self.class_mapper.get_common_classes(student_domain, teacher_domain)

        if not common_classes:
            return torch.tensor(0.0, device=student_logits.device, requires_grad=True)

        student_common = student_logits[:, common_classes]
        teacher_common = teacher_logits[:, common_classes]

        soft_teacher = F.softmax(teacher_common / self.temperature, dim=1)
        soft_student = F.softmax(student_common / self.temperature, dim=1)

        kl_loss = F.kl_div(
            F.log_softmax(student_common / self.temperature, dim=1),
            soft_teacher,
            reduction='batchmean'
        ) * (self.temperature ** 2)

        distillation_loss = kl_loss * self.scale

        if target_labels is not None:
            mask = target_labels != -1
            if mask.any():
                hard_loss = F.cross_entropy(student_logits[mask], target_labels[mask])
            else:
                hard_loss = 0
        else:
            hard_loss = 0

        if isinstance(distillation_loss, torch.Tensor) and isinstance(hard_loss, torch.Tensor):
            total_loss = self.alpha * distillation_loss + (1 - self.alpha) * hard_loss
        elif isinstance(distillation_loss, torch.Tensor):
            total_loss = distillation_loss
        elif isinstance(hard_loss, torch.Tensor):
            total_loss = hard_loss
        else:
            total_loss = torch.tensor(0.0, requires_grad=True)

        return total_loss


class MultiClassDiceLoss(nn.Module):
    def __init__(self, class_mapper):
        super(MultiClassDiceLoss, self).__init__()
        self.class_mapper = class_mapper

    def _one_hot_encoder(self, input_tensor, num_classes):
        tensor_list = []
        for i in range(num_classes):
            temp_prob = input_tensor == i
            tensor_list.append(temp_prob.unsqueeze(1))
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target):
        target = target.float()
        smooth = 1e-5

        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)

        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss

        return loss

    def forward(self, inputs, target, domain_id, weight=None, softmax=False):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)

        domain_classes = self.class_mapper.domain_class_maps[domain_id]['classes']
        num_classes = len(domain_classes)

        target = self._one_hot_encoder(target, self.class_mapper.get_max_classes())

        if weight is None:
            weight = [1] * num_classes

        class_wise_dice = []
        loss = 0.0

        for i, class_id in enumerate(domain_classes):
            if class_id < inputs.size(1) and class_id < target.size(1):
                dice = self._dice_loss(inputs[:, class_id], target[:, class_id])
                class_wise_dice.append(1.0 - dice.item())
                loss += dice * weight[i] if i < len(weight) else dice

        return loss / num_classes if num_classes > 0 else loss


class MultiClassCombinedLoss(nn.Module):
    def __init__(self, class_mapper, ce_weight=0.5, dice_weight=0.5, ignore_index=-1):
        super(MultiClassCombinedLoss, self).__init__()
        self.class_mapper = class_mapper
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ignore_index = ignore_index
        self.dice_loss = MultiClassDiceLoss(class_mapper)

    def forward(self, pred, target, domain_id):
        class_weights = self.class_mapper.get_class_weights(domain_id).to(pred.device)

        ce_loss = F.cross_entropy(pred, target, weight=class_weights, ignore_index=self.ignore_index)

        dice_loss = self.dice_loss(pred, target, domain_id, softmax=True)

        combined_loss = self.ce_weight * ce_loss + self.dice_weight * dice_loss

        return combined_loss, ce_loss, dice_loss


class BarlowTwinsLoss(nn.Module):

    def __init__(self, lambda_param=0.0051, scale=0.1):
        super().__init__()
        self.lambda_param = lambda_param
        self.scale = scale

    def forward(self, z1, z2):
        z1 = (z1 - z1.mean(dim=0)) / (z1.std(dim=0) + 1e-4)
        z2 = (z2 - z2.mean(dim=0)) / (z2.std(dim=0) + 1e-4)

        batch_size = z1.size(0)
        c = torch.mm(z1.T, z2) / batch_size

        on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
        off_diag = self.off_diagonal(c).pow_(2).sum()

        loss = self.scale * (on_diag + self.lambda_param * off_diag)
        return loss

    def off_diagonal(self, x):
        n, m = x.shape
        assert n == m
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


class ExperimentManager:

    def __init__(self, base_dir="./experiments"):
        self.base_dir = base_dir
        self.experiment_name = f"continual_learning_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.experiment_dir = os.path.join(base_dir, self.experiment_name)

        # 创建文件夹结构
        self.create_directories()

    def create_directories(self):
        directories = [
            self.experiment_dir,
            os.path.join(self.experiment_dir, "checkpoints"),
            os.path.join(self.experiment_dir, "segmentation_results"),
            os.path.join(self.experiment_dir, "visualizations"),
            os.path.join(self.experiment_dir, "evaluation_logs"),
            os.path.join(self.experiment_dir, "config")
        ]

        for directory in directories:
            os.makedirs(directory, exist_ok=True)

        print(f"Experiment directory created: {self.experiment_dir}")

    def get_checkpoint_dir(self, domain_id):
        domain_checkpoint_dir = os.path.join(self.experiment_dir, "checkpoints", f"domain_{domain_id}")
        os.makedirs(domain_checkpoint_dir, exist_ok=True)

        return domain_checkpoint_dir

    def get_results_dir(self, domain_id, domain_name):
        results_dir = os.path.join(self.experiment_dir, "segmentation_results", f"domain_{domain_id}_{domain_name}")
        os.makedirs(results_dir, exist_ok=True)
        return results_dir

    def get_visualization_dir(self, domain_id, domain_name):
        vis_dir = os.path.join(self.experiment_dir, "visualizations", f"domain_{domain_id}_{domain_name}")
        os.makedirs(vis_dir, exist_ok=True)
        return vis_dir

    def get_log_path(self, domain_id, domain_name):
        log_dir = os.path.join(self.experiment_dir, "evaluation_logs")
        return os.path.join(log_dir, f"evaluation_domain_{domain_id}_{domain_name}.txt")


class SegmentationResultSaver:
    def __init__(self, experiment_manager):
        self.experiment_manager = experiment_manager
        self.color_map = self._create_color_map()

    def _create_color_map(self):
        colors = [
            [0, 0, 0],  # 0: 背景 - 黑色
            [255, 0, 0],  # 1: 类别1 - 红色
            [0, 255, 0],  # 2: 类别2 - 绿色
            [0, 0, 255],  # 3: 类别3 - 蓝色
            [255, 255, 0],  # 4: 类别4 - 黄色
            [255, 0, 255],  # 5: 类别5 - 紫色
            [0, 255, 255],  # 6: 类别6 - 青色
            [128, 128, 128],  # 7: 类别7 - 灰色
        ]
        return np.array(colors, dtype=np.uint8)

    def save_predictions(self, images, predictions, targets, domain_id, domain_name,
                         batch_idx=0, save_overlays=True):
        results_dir = self.experiment_manager.get_results_dir(domain_id, domain_name)
        vis_dir = self.experiment_manager.get_visualization_dir(domain_id, domain_name)

        batch_size = images.size(0)

        for i in range(batch_size):
            sample_idx = batch_idx * batch_size + i

            image = images[i].cpu().numpy()
            pred = predictions[i].cpu().numpy().astype(np.uint8)
            target = targets[i].cpu().numpy().astype(np.uint8) if targets is not None else None

            if image.shape[0] == 1:
                image = image[0]
                image = (image * 255).astype(np.uint8)
            else:
                image = np.transpose(image, (1, 2, 0))
                image = (image * 255).astype(np.uint8)

            pred_path = os.path.join(results_dir, f"pred_{sample_idx:04d}.png")
            Image.fromarray(pred).save(pred_path)

            if target is not None:
                target_path = os.path.join(results_dir, f"target_{sample_idx:04d}.png")
                Image.fromarray(target).save(target_path)

            if save_overlays:
                self._save_colored_results(image, pred, target, vis_dir, sample_idx)

    def _save_colored_results(self, image, pred, target, vis_dir, sample_idx):
        pred_colored = self._apply_color_map(pred)

        pred_colored_path = os.path.join(vis_dir, f"pred_colored_{sample_idx:04d}.png")
        Image.fromarray(pred_colored).save(pred_colored_path)

        if target is not None:
            target_colored = self._apply_color_map(target)
            target_colored_path = os.path.join(vis_dir, f"target_colored_{sample_idx:04d}.png")
            Image.fromarray(target_colored).save(target_colored_path)

            self._create_comparison_plot(image, pred_colored, target_colored, vis_dir, sample_idx)

    def _apply_color_map(self, mask):
        h, w = mask.shape
        colored = np.zeros((h, w, 3), dtype=np.uint8)

        for class_id in range(min(len(self.color_map), mask.max() + 1)):
            colored[mask == class_id] = self.color_map[class_id]

        return colored

    def _create_comparison_plot(self, image, pred_colored, target_colored, vis_dir, sample_idx):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        if len(image.shape) == 2:
            axes[0].imshow(image, cmap='gray')
        else:
            axes[0].imshow(image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')

        axes[1].imshow(pred_colored)
        axes[1].set_title('Prediction')
        axes[1].axis('off')

        axes[2].imshow(target_colored)
        axes[2].set_title('Ground Truth')
        axes[2].axis('off')

        plt.tight_layout()
        comparison_path = os.path.join(vis_dir, f"comparison_{sample_idx:04d}.png")
        plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
        plt.close()

    def save_metrics_summary(self, metrics, domain_id, domain_name):
        vis_dir = self.experiment_manager.get_visualization_dir(domain_id, domain_name)

        dice_scores = []
        class_names = []

        for metric_name, stats in metrics.items():
            if 'dice_class' in metric_name and stats['mean'] != float('inf'):
                dice_scores.append(stats['mean'])
                class_names.append(metric_name.replace('dice_class_', 'Class '))

        if dice_scores:
            plt.figure(figsize=(10, 6))
            bars = plt.bar(class_names, dice_scores, color=['red', 'green', 'blue', 'orange'][:len(dice_scores)])
            plt.title(f'Dice Scores by Class - {domain_name}')
            plt.ylabel('Dice Score')
            plt.ylim(0, 1)

            for bar, score in zip(bars, dice_scores):
                plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                         f'{score:.3f}', ha='center', va='bottom')

            plt.xticks(rotation=45)
            plt.tight_layout()

            metrics_plot_path = os.path.join(vis_dir, f"dice_scores_summary.png")
            plt.savefig(metrics_plot_path, dpi=150, bbox_inches='tight')
            plt.close()