import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torch.optim as optim
import copy
from torch.utils.data import DataLoader
import os

from tqdm import tqdm

from dataset import BaseDataSets
from utils import RandomGenerator
from swin_transformer_encoder_segment import SwinSegNet
from utils_mnms_deep import SegmentationMetrics, MultiClassCombinedLoss, KnowledgeDistillationLoss, ExperimentManager, SegmentationResultSaver
import argparse
import json


def parse_args():
    parser = argparse.ArgumentParser(description='CPFC Continual Learning Framework')

    parser.add_argument('--device', type=str, default='cuda:0',
                        help='Device to use (cuda:0, cpu, or auto)')

    parser.add_argument('--img_size', type=int, default=128,
                        help='Input image size')
    parser.add_argument('--embed_dim', type=int, default=96,
                        help='Embedding dimension')
    parser.add_argument('--depths', type=int, nargs='+', default=[2, 2, 6, 2],
                        help='Depths of each stage')
    parser.add_argument('--num_heads', type=int, nargs='+', default=[3, 6, 12, 24],
                        help='Number of attention heads')
    parser.add_argument('--window_size', type=int, default=8,
                        help='Window size for attention')
    parser.add_argument('--drop_rate', type=float, default=0.1,
                        help='Dropout rate')
    parser.add_argument('--attn_drop_rate', type=float, default=0.1,
                        help='Attention dropout rate')
    parser.add_argument('--drop_path_rate', type=float, default=0.2,
                        help='Drop path rate')
    parser.add_argument('--deep_supervision', action='store_true',
                        help='Use deep supervision')
    parser.add_argument('--use_attention', action='store_true', default=True,
                        help='Use attention mechanism')
    parser.add_argument('--use_aspp', action='store_true', default=True,
                        help='Use ASPP module')
    parser.add_argument('--use_multiscale_fusion', action='store_true',
                        help='Use multiscale fusion')

    parser.add_argument('--batch_size', type=int, default=24,
                        help='Batch size for training')
    parser.add_argument('--source_epochs', type=int, default=400,
                        help='Number of epochs for source domain training')
    parser.add_argument('--target_epochs', type=int, default=300,
                        help='Number of epochs for target domain training')
    parser.add_argument('--target_size', type=int, nargs=2, default=[128, 128],
                        help='Target size for images')
    parser.add_argument('--num_workers', type=int, default=2,
                        help='Number of workers for data loading')

    parser.add_argument('--data_root', type=str, default='./datasets/mnms_dataset/transunet_mnms/mnms/',
                        help='Root directory for datasets')
    parser.add_argument('--domain_config', type=str, default=None,
                        help='Path to domain configuration JSON file')

    return parser.parse_args()


def get_domain_configs(args):
    if args.domain_config:
        with open(args.domain_config, 'r') as f:
            return json.load(f)


class ClassPrototypeMemoryBank:

    def __init__(self, num_classes, feature_dim=256, momentum=0.99, confidence_threshold=0.7):
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.momentum = momentum
        self.confidence_threshold = confidence_threshold

        self.prototypes = torch.randn(num_classes, feature_dim)
        self.prototypes = F.normalize(self.prototypes, dim=1)
        self.prototype_counts = torch.zeros(num_classes)
        self.initialized = torch.zeros(num_classes, dtype=torch.bool)

    def to(self, device):
        self.prototypes = self.prototypes.to(device)
        self.prototype_counts = self.prototype_counts.to(device)
        self.initialized = self.initialized.to(device)

        return self

    def update_prototypes(self, features, pseudo_labels, confidence_scores):

        if features.numel() == 0:
            return

        device = features.device
        self.prototypes = self.prototypes.to(device)
        self.prototype_counts = self.prototype_counts.to(device)
        self.initialized = self.initialized.to(device)

        high_conf_mask = confidence_scores > self.confidence_threshold

        for class_id in range(self.num_classes):
            class_mask = (pseudo_labels == class_id) & high_conf_mask

            if class_mask.sum() > 0:
                class_features = features[class_mask]  # [N, D]
                class_confidences = confidence_scores[class_mask]  # [N]

                weighted_features = (class_features * class_confidences.unsqueeze(1)).sum(dim=0)
                total_weight = class_confidences.sum()

                if total_weight > 0:
                    new_prototype = weighted_features / total_weight
                    new_prototype = F.normalize(new_prototype, dim=0)

                    if not self.initialized[class_id]:
                        self.prototypes[class_id] = new_prototype
                        self.prototype_counts[class_id] = 1
                        self.initialized[class_id] = True
                    else:
                        self.prototypes[class_id] = (1 - self.momentum) * self.prototypes[class_id] + \
                                                    self.momentum * new_prototype
                        self.prototypes[class_id] = F.normalize(self.prototypes[class_id], dim=0)
                        self.prototype_counts[class_id] += 1

    def get_prototypes(self):
        return F.normalize(self.prototypes, dim=1)


class PrototypeGuidedContrastiveLoss(nn.Module):

    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, prototypes, pseudo_labels, confidence_scores, confidence_threshold=0.7):

        if features.numel() == 0 or prototypes.numel() == 0:
            return torch.tensor(0.0, device=features.device, requires_grad=True)

        high_conf_mask = confidence_scores > confidence_threshold
        valid_indices = torch.where(high_conf_mask)[0]

        if len(valid_indices) == 0:
            return torch.tensor(0.0, device=features.device, requires_grad=True)

        valid_features = features[valid_indices]  # [N, D]
        valid_labels = pseudo_labels[valid_indices]  # [N]
        valid_confidences = confidence_scores[valid_indices]  # [N]

        valid_features = F.normalize(valid_features, dim=1)
        prototypes = F.normalize(prototypes, dim=1)

        similarity_matrix = torch.mm(valid_features, prototypes.t()) / self.temperature

        targets = torch.zeros_like(similarity_matrix)
        for i, label in enumerate(valid_labels):
            if 0 <= label < prototypes.size(0):
                targets[i, label] = 1.0

        log_prob = F.log_softmax(similarity_matrix, dim=1)
        loss = -(targets * log_prob).sum(dim=1)

        weighted_loss = (loss * valid_confidences).mean()

        return weighted_loss


class ConfidenceWeightedCrossEntropyLoss(nn.Module):

    def __init__(self, confidence_threshold=0.7, ignore_index=-1):
        super().__init__()
        self.confidence_threshold = confidence_threshold
        self.ignore_index = ignore_index

    def forward(self, logits, pseudo_labels, confidence_scores):

        B, C, H, W = logits.shape

        logits = logits.permute(0, 2, 3, 1).reshape(-1, C)
        pseudo_labels = pseudo_labels.reshape(-1)
        confidence_scores = confidence_scores.reshape(-1)

        high_conf_mask = confidence_scores > self.confidence_threshold
        valid_mask = (pseudo_labels != self.ignore_index) & high_conf_mask

        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        valid_logits = logits[valid_mask]
        valid_labels = pseudo_labels[valid_mask]
        valid_confidences = confidence_scores[valid_mask]

        ce_loss = F.cross_entropy(valid_logits, valid_labels, reduction='none')

        weighted_loss = (ce_loss * valid_confidences).mean()

        return weighted_loss


class PseudoLabelGenerator:

    def __init__(self, model, class_mapper,
                 confidence_threshold=0.6,
                 entropy_threshold=0.6,
                 min_samples_per_class=30):
        self.model = model
        self.class_mapper = class_mapper
        self.confidence_threshold = confidence_threshold
        self.entropy_threshold = entropy_threshold
        self.min_samples_per_class = min_samples_per_class

    def generate_pseudo_labels_with_confidence(self, unlabeled_loader, source_domain, target_domain, device):
        self.model.eval()
        pseudo_labels = []
        images = []
        confidence_maps = []

        common_classes = self.class_mapper.get_common_classes(source_domain, target_domain)
        print(f"Common classes between domains {source_domain} and {target_domain}: {common_classes}")

        with torch.no_grad():
            for batch in unlabeled_loader:
                if isinstance(batch, dict):
                    data = batch['image'].to(device)
                else:
                    data, _ = batch
                    data = data.to(device)

                if data.dim() == 3:
                    data = data.unsqueeze(1)

                output = self.model(data, encoder_only=False, return_aux=False)
                probs = F.softmax(output, dim=1)

                if len(common_classes) > 0:
                    common_probs = probs[:, common_classes]
                    max_probs, pred_indices = torch.max(common_probs, dim=1)

                    pred_labels = torch.zeros_like(pred_indices)
                    for i, class_idx in enumerate(common_classes):
                        pred_labels[pred_indices == i] = class_idx
                else:
                    max_probs, pred_labels = torch.max(probs, dim=1)

                entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=1)

                max_entropy = np.log(len(common_classes)) if len(common_classes) > 1 else 1.0
                normalized_entropy = entropy / max_entropy
                adjusted_confidence = max_probs * (1.0 - normalized_entropy)
                adjusted_confidence = torch.clamp(adjusted_confidence, 0, 1)

                for i in range(data.size(0)):
                    pixel_confidence = max_probs[i]
                    pixel_entropy = entropy[i]
                    pred_label = pred_labels[i].clone()
                    adj_confidence = adjusted_confidence[i]

                    confident_pixels = (pixel_confidence > self.confidence_threshold) & \
                                       (pixel_entropy < self.entropy_threshold)

                    confident_ratio = confident_pixels.float().mean()

                    if confident_ratio > 0.15:
                        pseudo_label = pred_label.clone()
                        pseudo_label[~confident_pixels] = -1

                        pseudo_labels.append(pseudo_label.cpu())
                        images.append(data[i].cpu())
                        confidence_maps.append(adj_confidence.cpu())

        print(f"Generated {len(pseudo_labels)} pseudo-labeled samples with confidence maps")
        return images, pseudo_labels, confidence_maps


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

    def get_common_classes(self, domain1, domain2):
        classes1 = set(self.domain_class_maps[domain1]['classes'])
        classes2 = set(self.domain_class_maps[domain2]['classes'])

        return sorted(list(classes1.intersection(classes2)))

    def map_labels(self, labels, from_domain, to_domain=None):
        if to_domain is None:
            return labels

        from_classes = self.domain_class_maps[from_domain]['classes']
        to_classes = self.domain_class_maps[to_domain]['classes']

        mapped_labels = labels.clone()

        for cls in from_classes:
            if cls not in to_classes:
                mapped_labels[labels == cls] = -1

        return mapped_labels

    def get_class_weights(self, domain_id):
        domain_classes = self.domain_class_maps[domain_id]['classes']
        weights = torch.ones(self.get_max_classes())

        for cls in domain_classes:
            weights[cls] = self.class_weights.get(cls, 1.0)

        return weights

    def create_loss_mask(self, labels, domain_id):
        domain_classes = self.domain_class_maps[domain_id]['classes']
        mask = torch.zeros_like(labels, dtype=torch.bool)

        for cls in domain_classes:
            mask |= (labels == cls)

        return mask


class ProjectionHead(nn.Module):
    def __init__(self, input_dim, hidden_dim=2048, output_dim=256, use_bn=True, dropout=0.1):
        super().__init__()
        layers = []

        layers.append(nn.Linear(input_dim, hidden_dim))
        if use_bn:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(nn.ReLU(inplace=True))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))

        layers.append(nn.Linear(hidden_dim, hidden_dim))
        if use_bn:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(nn.ReLU(inplace=True))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))

        layers.append(nn.Linear(hidden_dim, output_dim))
        self.projection = nn.Sequential(*layers)

    def forward(self, x):
        return self.projection(x)


class FeatureMemory:
    def __init__(self, memory_size=1000, feature_dim=768):
        self.memory_size = memory_size
        self.feature_dim = feature_dim
        self.features = []
        self.labels = []

    def add_features(self, features, labels):
        for feat, label in zip(features, labels):
            if len(self.features) < self.memory_size:
                self.features.append(feat.cpu())
                self.labels.append(label.cpu())
            else:
                idx = np.random.randint(0, len(self.features))
                self.features[idx] = feat.cpu()
                self.labels[idx] = label.cpu()

    def sample_features(self, batch_size, device):
        if len(self.features) == 0:
            return None, None

        sample_size = min(max(1, batch_size), len(self.features))
        if sample_size <= 0:
            return None, None

        try:
            indices = np.random.choice(len(self.features), sample_size, replace=False)
            if len(indices) == 0:
                return None, None

            sampled_features = torch.stack([self.features[i] for i in indices]).to(device)
            sampled_labels = torch.stack([self.labels[i] for i in indices]).to(device)
            return sampled_features, sampled_labels

        except Exception as e:
            print(f"Warning: Error sampling features: {e}")
            return None, None


class CPFCContinualLearningFramework:
    def __init__(self, device='cuda', img_size=128, **model_kwargs):
        self.device = device
        self.img_size = img_size
        self.current_domain = 0
        self.model_kwargs = model_kwargs

        self.experiment_manager = ExperimentManager()
        self.result_saver = SegmentationResultSaver(self.experiment_manager)

        self.class_mapper = DynamicClassMapper()

        self.model = None
        self.teacher_model = None

        self.prototype_memory = None
        self.projection_head = None
        self.pseudo_label_generator = None
        self.feature_memory = None

        self.prototype_contrastive_loss = None
        self.confidence_weighted_ce_loss = None
        self.segmentation_loss = None
        self.kd_loss = None

        self.metrics_calculator = None

    def register_domain(self, domain_id, domain_classes, class_names=None):
        self.class_mapper.register_domain(domain_id, domain_classes, class_names)

        if self.model is None:
            self._initialize_model()

    def _initialize_model(self):
        max_classes = self.class_mapper.get_max_classes()
        projection_dim = 256

        self.model = SwinSegNet(
            img_size=self.img_size,
            patch_size=4,
            in_chans=1,
            num_classes=max_classes,
            embed_dim=self.model_kwargs.get('embed_dim', 96),
            depths=self.model_kwargs.get('depths', [2, 2, 6, 2]),
            num_heads=self.model_kwargs.get('num_heads', [3, 6, 12, 24]),
            window_size=self.model_kwargs.get('window_size', 8),
            drop_rate=self.model_kwargs.get('drop_rate', 0.1),
            attn_drop_rate=self.model_kwargs.get('attn_drop_rate', 0.1),
            drop_path_rate=self.model_kwargs.get('drop_path_rate', 0.1),
            deep_supervision=self.model_kwargs.get('deep_supervision', False),
            use_attention=self.model_kwargs.get('use_attention', True),
            use_aspp=self.model_kwargs.get('use_aspp', True),
            use_multiscale_fusion=self.model_kwargs.get('use_multiscale_fusion', False)
        ).to(self.device)

        self.projection_head = ProjectionHead(
            input_dim=self.model.encoder_final_dim,
            hidden_dim=2048,
            output_dim=projection_dim
        ).to(self.device)

        self.prototype_memory = ClassPrototypeMemoryBank(
            num_classes=max_classes,
            feature_dim=projection_dim,
            momentum=0.99,
            confidence_threshold=0.7
        ).to(self.device)

        self.prototype_contrastive_loss = PrototypeGuidedContrastiveLoss(temperature=0.1)
        self.confidence_weighted_ce_loss = ConfidenceWeightedCrossEntropyLoss(
            confidence_threshold=0.7, ignore_index=-1
        )
        self.segmentation_loss = MultiClassCombinedLoss(
            self.class_mapper, ce_weight=0.5, dice_weight=0.5, ignore_index=-1
        )
        self.kd_loss = KnowledgeDistillationLoss(
            self.class_mapper, temperature=4.0, alpha=0.7, scale=0.01
        )

        self.pseudo_label_generator = PseudoLabelGenerator(
            self.model, self.class_mapper,
            confidence_threshold=0.6,
            entropy_threshold=0.6,
            min_samples_per_class=30
        )

        self.feature_memory = FeatureMemory(
            memory_size=4000,
            feature_dim=self.model.encoder_final_dim
        )

        self.metrics_calculator = SegmentationMetrics(
            self.class_mapper, ignore_index=0
        )

    def process_batch(self, batch):
        if isinstance(batch, dict):
            data = batch['image']
            target = batch['label']
        else:
            data, target = batch

        data = data.to(self.device)
        target = target.to(self.device)

        if data.dim() == 3:
            data = data.unsqueeze(1)
        if target.dim() == 3:
            target = target.squeeze()

        return data, target

    def process_generative_batch(self, batch):
        if isinstance(batch, dict):
            data = batch['image']
        else:
            data = batch

        data = data.to(self.device)

        if data.dim() == 3:
            data = data.unsqueeze(1)

        return data

    def _prepare_spatial_features(self, encoder_features, target_shape):
        B, D = encoder_features.shape
        H, W = target_shape

        spatial_features = encoder_features.unsqueeze(-1).unsqueeze(-1)
        spatial_features = spatial_features.expand(-1, -1, H, W)

        return spatial_features

    def train_source_domain(self, source_loader, domain_id, epochs=100):
        self.model.train()
        self.current_domain = domain_id

        optimizer = optim.AdamW(self.model.parameters(), lr=1e-4, weight_decay=0.01)

        max_iterations = 30000
        iter_num = 0
        max_epoch = max_iterations // len(source_loader) + 1

        iterator = tqdm(range(max_epoch), ncols=70)

        for epoch in iterator:
            total_loss = 0
            total_samples = 0

            for batch_idx, batch in enumerate(source_loader):
                if iter_num >= max_iterations:
                    break

                data, target = self.process_batch(batch)
                batch_size = data.size(0)

                if self.model.deep_supervision:
                    seg_output, aux_outputs = self.model(data, encoder_only=False, return_aux=True)
                    combined_loss, ce_loss, dice_loss = self.segmentation_loss(seg_output, target.long(), domain_id)

                    aux_loss = 0
                    aux_weights = [0.4, 0.3, 0.2]
                    for i, aux_output in enumerate(aux_outputs):
                        weight = aux_weights[i] if i < len(aux_weights) else 0.1
                        aux_combined_loss, _, _ = self.segmentation_loss(aux_output, target.long(), domain_id)
                        aux_loss += weight * aux_combined_loss

                    total_loss = combined_loss + aux_loss
                else:
                    seg_output = self.model(data, encoder_only=False, return_aux=False)
                    combined_loss, ce_loss, dice_loss = self.segmentation_loss(seg_output, target.long(), domain_id)
                    total_loss = combined_loss

                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()

                total_loss += combined_loss.item() * batch_size
                total_samples += batch_size
                iter_num += 1

                if batch_idx % 10 == 0:
                    print(f'Epoch {epoch}, Batch {batch_idx}: Loss = {combined_loss.item():.4f}')

            if iter_num >= max_iterations:
                break

            avg_loss = total_loss / total_samples
            print(f'Epoch {epoch} - Avg Loss: {avg_loss:.4f}')

        self._store_domain_features(source_loader, domain_id)

    def train_target_domain_with_cpfc(self, target_loader, source_domain_id, target_domain_id, epochs=100):
        self.current_domain = target_domain_id

        if self.teacher_model is not None:
            del self.teacher_model

        self.teacher_model = copy.deepcopy(self.model).to(self.device)
        self.teacher_model.eval()

        optimizer = torch.optim.AdamW(
            list(self.model.parameters()) + list(self.projection_head.parameters()),
            lr=1e-4, weight_decay=1e-4
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        tau_c = 0.70
        lambda_cr = 1.0
        lambda_kd = 0.5

        for epoch in range(epochs):
            self.model.train()
            self.projection_head.train()

            total_loss_meter = 0
            total_target_loss = 0
            total_cr_loss = 0
            total_kd_loss = 0

            progress_bar = tqdm(enumerate(target_loader), total=len(target_loader), desc=f'Epoch {epoch}')

            for batch_idx, batch in progress_bar:
                x_t, _ = self.process_batch(batch)

                x_replay = self.process_generative_batch(batch)

                with torch.no_grad():
                    t_enc_curr = self.teacher_model(x_t, encoder_only=True)
                    t_proj_ref = self.projection_head(t_enc_curr)
                    t_logits_curr = self.teacher_model(x_t, encoder_only=False, return_aux=False)

                    t_probs_curr = F.softmax(t_logits_curr, dim=1)
                    q_curr, y_hat = torch.max(t_probs_curr, dim=1)  # q(i), y_hat(i)

                    t_logits_replay = self.teacher_model(x_replay, encoder_only=False, return_aux=False)
                    t_probs_replay = F.softmax(t_logits_replay, dim=1)
                    q_replay, y_replay = torch.max(t_probs_replay, dim=1)

                s_enc_curr = self.model(x_t, encoder_only=True)
                s_proj_c = self.projection_head(s_enc_curr)
                s_logits_curr = self.model(x_t, encoder_only=False, return_aux=False)

                s_enc_replay = self.model(x_replay, encoder_only=True)
                s_proj_r = self.projection_head(s_enc_replay)  #

                H, W = x_t.shape[2], x_t.shape[3]

                def format_feats(feat_map):
                    spatial = self._prepare_spatial_features(feat_map, (H, W))
                    return spatial.permute(0, 2, 3, 1).reshape(-1, feat_map.size(1))

                feat_ref_flat = format_feats(t_proj_ref)
                feat_c_flat = format_feats(s_proj_c.detach())
                feat_r_flat = format_feats(s_proj_r.detach())

                y_hat_flat = y_hat.reshape(-1)
                y_replay_flat = y_replay.reshape(-1)

                q_curr_flat = q_curr.reshape(-1)
                q_replay_flat = q_replay.reshape(-1)

                tri_features = torch.cat([feat_ref_flat, feat_c_flat, feat_r_flat], dim=0)
                tri_labels = torch.cat([y_hat_flat, y_hat_flat, y_replay_flat], dim=0)
                tri_confs = torch.cat([q_curr_flat, q_curr_flat, q_replay_flat], dim=0)

                self.prototype_memory.update_prototypes(tri_features, tri_labels, tri_confs)

                loss_target = self.confidence_weighted_ce_loss(
                    s_logits_curr, y_hat, q_curr, threshold=tau_c
                )

                loss_kd = self.kd_loss(s_logits_curr, t_logits_curr)

                prototypes = self.prototype_memory.get_prototypes().detach()

                loss_cr_c = self.prototype_contrastive_loss(
                    format_feats(s_proj_c), prototypes, y_hat_flat, q_curr_flat
                )

                loss_cr_r = self.prototype_contrastive_loss(
                    format_feats(s_proj_r), prototypes, y_replay_flat, q_replay_flat
                )

                loss_cr = loss_cr_c + loss_cr_r

                total_loss = loss_target + lambda_cr * loss_cr + lambda_kd * loss_kd

                optimizer.zero_grad()
                total_loss.backward()
                # Gradient clipping for stability
                torch.nn.utils.clip_grad_norm_(
                    list(self.model.parameters()) + list(self.projection_head.parameters()),
                    max_norm=1.0
                )
                optimizer.step()


                total_loss_meter += total_loss.item()
                total_target_loss += loss_target.item()
                total_cr_loss += loss_cr.item()
                total_kd_loss += loss_kd.item()

                progress_bar.set_postfix({
                    'L_tgt': f'{loss_target.item():.3f}',
                    'L_cr': f'{loss_cr.item():.3f}',
                    'L_kd': f'{loss_kd.item():.3f}'
                })

            scheduler.step()

        self._store_domain_features(target_loader, target_domain_id)

    def _store_domain_features(self, data_loader, domain_id):
        self.model.eval()
        features_list = []
        labels_list = []

        with torch.no_grad():
            for batch in data_loader:
                data, target = self.process_batch(batch)
                features = self.model(data, encoder_only=True)

                features_list.extend(features.cpu())
                if target.max() == 0:
                    dummy_labels = torch.zeros(features.size(0), dtype=torch.long)
                    labels_list.extend(dummy_labels)
                else:
                    labels_list.extend(target.cpu())

        self.feature_memory.add_features(features_list, labels_list)

    def evaluate_domain_detailed(self, data_loader, domain_id, domain_name="Current", save_results=True):
        self.model.eval()
        all_metrics = []
        total_loss = 0
        batch_count = 0

        with torch.no_grad():
            for batch_idx, batch in enumerate(data_loader):
                data, target = self.process_batch(batch)

                output = self.model(data, encoder_only=False, return_aux=False)

                labeled_pixels = (target != 0).sum().item()
                if labeled_pixels == 0:
                    continue

                loss_fn = nn.CrossEntropyLoss(ignore_index=0)
                loss = loss_fn(output, target.long())
                total_loss += loss.item()
                batch_count += 1

                pred = output.argmax(dim=1)

                if save_results:
                    self.result_saver.save_predictions(
                        data, pred, target, domain_id, domain_name,
                        batch_idx, save_overlays=True
                    )

                for i in range(pred.size(0)):
                    sample_pred = pred[i]
                    sample_target = target[i]

                    if (sample_target != 0).sum() > 0:
                        metrics = self.metrics_calculator.compute_metrics(sample_pred, sample_target, domain_id)
                        all_metrics.append(metrics)

                if batch_idx % 10 == 0:
                    print(f"Processed batch {batch_idx}/{len(data_loader)}")

        if not all_metrics:
            print("No valid samples for evaluation!")
            return {}

        aggregated_metrics = {}
        metric_keys = all_metrics[0].keys()

        for key in metric_keys:
            if 'hd' in key:
                values = [m[key] for m in all_metrics if m[key] != float('inf')]
                if values:
                    aggregated_metrics[key] = {
                        'mean': np.mean(values),
                        'std': np.std(values),
                        'median': np.median(values)
                    }
                else:
                    aggregated_metrics[key] = {
                        'mean': float('inf'),
                        'std': 0,
                        'median': float('inf')
                    }
            else:
                values = [m[key] for m in all_metrics]
                aggregated_metrics[key] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'median': np.median(values)
                }


        for metric_name, stats in aggregated_metrics.items():
            if stats['mean'] != float('inf'):
                print(f"{metric_name:<20} {stats['mean']:<10.4f} {stats['std']:<10.4f} {stats['median']:<10.4f}")
            else:
                print(f"{metric_name:<20} {'inf':<10} {'N/A':<10} {'inf':<10}")

        if save_results:
            log_path = self.experiment_manager.get_log_path(domain_id, domain_name)

            with open(log_path, 'w') as f:
                f.write(f"{domain_name} Domain Evaluation Results\n")
                f.write(f"{'=' * 60}\n")
                f.write(f"Average Loss: {total_loss / batch_count:.4f}\n")
                f.write(f"Number of valid samples: {len(all_metrics)}\n")
                f.write(f"\nDetailed Metrics:\n")
                for metric_name, stats in aggregated_metrics.items():
                    f.write(
                        f"{metric_name}: Mean={stats['mean']:.4f}, Std={stats['std']:.4f}, Median={stats['median']:.4f}\n")

            print(f"\nResults saved to: {log_path}")
            self.result_saver.save_metrics_summary(aggregated_metrics, domain_id, domain_name)

        return aggregated_metrics

    def save_checkpoint(self, domain_id, epoch=None):
        checkpoint_dir = self.experiment_manager.get_checkpoint_dir(domain_id)

        if epoch is not None:
            checkpoint_name = f"cpfc_checkpoint_domain_{domain_id}_epoch_{epoch}.pth"
        else:
            checkpoint_name = f"cpfc_checkpoint_domain_{domain_id}_final.pth"

        checkpoint_path = os.path.join(checkpoint_dir, checkpoint_name)

        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'projection_head_state_dict': self.projection_head.state_dict(),
            'current_domain': self.current_domain,
            'domain_id': domain_id,
            'class_mapper': self.class_mapper,
        }
        torch.save(checkpoint, checkpoint_path)
        print(f"CPFC checkpoint saved to {checkpoint_path}")

        return checkpoint_path


def main():
    args = parse_args()

    if args.device == 'auto':
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    domain_configs = get_domain_configs(args)

    framework = CPFCContinualLearningFramework(
        device=device,
        img_size=args.img_size,
        embed_dim=args.embed_dim,
        depths=args.depths,
        num_heads=args.num_heads,
        window_size=args.window_size,
        drop_rate=args.drop_rate,
        attn_drop_rate=args.attn_drop_rate,
        drop_path_rate=args.drop_path_rate,
        deep_supervision=args.deep_supervision,
        use_attention=args.use_attention,
        use_aspp=args.use_aspp,
        use_multiscale_fusion=args.use_multiscale_fusion
    )

    for config in domain_configs:
        framework.register_domain(
            config['domain_id'],
            config['classes'],
            config['class_names']
        )

    all_domain_results = {}

    for domain_id, config in enumerate(domain_configs):
        train_dataset = BaseDataSets(
            base_dir=config['train_data_dir'],
            split=config['split'],
            transform=RandomGenerator(output_size=args.target_size) if config['has_labels'] else None,
            domain_id=config['domain_id'],
            target_size=tuple(args.target_size)
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True
        )

        print(f"Domain {domain_id} training dataset size: {len(train_dataset)} samples")

        if domain_id == 0:
            framework.train_source_domain(
                train_loader,
                domain_id=domain_id,
                epochs=args.source_epochs
            )
        else:
            framework.train_target_domain_with_cpfc(
                train_loader,
                source_domain_id=0,
                target_domain_id=domain_id,
                epochs=args.target_epochs
            )

        try:
            test_dataset = BaseDataSets(
                base_dir=config['test_data_dir'],
                split='test',
                transform=None,
                domain_id=config['domain_id'],
                target_size=tuple(args.target_size)
            )

            test_loader = DataLoader(
                test_dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=True,
                drop_last=False
            )

            print(f"Domain {domain_id} test dataset size: {len(test_dataset)} samples")

            domain_results = framework.evaluate_domain_detailed(
                test_loader,
                domain_id=domain_id,
                domain_name=config['name'],
                save_results=True
            )

            all_domain_results[config['name']] = domain_results

        except Exception as e:
            framework.evaluate_domain_detailed(
                train_loader,
                domain_id=domain_id,
                domain_name=config['name'] + "_train"
            )

        framework.save_checkpoint(domain_id=domain_id)


if __name__ == '__main__':
    main()
