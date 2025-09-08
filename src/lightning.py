import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
import math
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm

from src import metrics, utils
from src.const import N_RESIDUE_TYPES
from src.flow_matching import FlowMatching
from src.datasets import (
    get_dataloader, collate
)
from src.molecule_builder import build_molecules

class MedusaFlowModel(pl.LightningModule):
    """MedusaFlow: Flow Matching based model for protein-ligand generation"""
    train_dataset = None
    val_dataset = None
    test_dataset = None
    starting_epoch = None
    metrics: Dict[str, List[float]] = {}

    FRAMES = 100

    def __init__(self, **kwargs):
        super(MedusaFlowModel, self).__init__()

        self.save_hyperparameters()
        self.batch_size = kwargs['batch_size']  
        self.lr = kwargs['lr']
        self.torch_device = kwargs['torch_device']
        self.test_epochs = kwargs['test_epochs']
        self.n_stability_samples = kwargs['n_stability_samples']
        self.log_iterations = kwargs['log_iterations']
        self.samples_dir = kwargs['samples_dir']
        self.data_augmentation = kwargs['data_augmentation']
        self.center_of_mass = kwargs['center_of_mass']
        self.dataset = kwargs['dataset']
        self.table_name = kwargs['table_name']

        self.validation_step_outputs = []
        self.training_step_outputs = []
        self.test_step_outputs = []

        self.num_classes = kwargs['dataset'].node_nf
        
        self.flow_matching = FlowMatching(**kwargs)

    def setup(self, stage: Optional[str] = None):            
        if stage == 'fit':
            self.train_dataset = self.dataset(
                split='train',
                device=self.torch_device,
                table_name=self.table_name
            )
            self.val_dataset = self.dataset(
                split='val',
                device=self.torch_device,
                table_name=self.table_name
            )
        elif stage == 'val':
            self.val_dataset = self.dataset(
                split='val',
                device=self.torch_device,
                table_name=self.table_name
            )
        else:
            raise NotImplementedError

    def train_dataloader(self, collate_fn=collate):
        return get_dataloader(self.train_dataset, self.batch_size, collate_fn=collate_fn, shuffle=True)

    def val_dataloader(self, collate_fn=collate):
        return get_dataloader(self.val_dataset, self.batch_size, collate_fn=collate_fn)

    def test_dataloader(self, collate_fn=collate):
        return get_dataloader(self.test_dataset, self.batch_size, collate_fn=collate_fn)

    def forward(self, data, training):
        x = data['positions']

        node_mask = data['node_mask']
        node_sample_mask = data['node_sample_mask']

        center_of_mass_mask = ~node_sample_mask & node_mask
        center_of_mass_mask = torch.where(center_of_mass_mask.sum(dim=1, keepdim=True) == 0, torch.ones_like(center_of_mass_mask), center_of_mass_mask)
        center_of_mass_mask *= node_mask

        x = utils.remove_partial_mean_with_mask(x, node_mask, center_of_mass_mask)
        utils.assert_partial_mean_zero_with_mask(x, node_mask, center_of_mass_mask)

        # Applying random rotation
        if training and self.data_augmentation:
            x = utils.random_rotation(x)

        data['positions'] = x

        return self.flow_matching.forward(data)

    def training_step(self, data, *args):
        loss = self.forward(data, training=True)
        
        training_metrics = {
            'loss': loss,
        }
        if self.log_iterations is not None and self.global_step % self.log_iterations == 0:
            for metric_name, metric in training_metrics.items():
                self.metrics.setdefault(f'{metric_name}/train', []).append(metric)
                self.log(f'{metric_name}/train', metric, prog_bar=True)
        
        return training_metrics

    def validation_step(self, data, *args):
        loss = self.forward(data, training=False)
        
        rt = {
            'loss': loss,
        }
        self.validation_step_outputs.append(rt)
        return rt

    def test_step(self, data, *args):
        loss = self.forward(data, training=False)
        
        rt = {
            'loss': loss,
        }
        self.test_step_outputs.append(rt)
        return rt

    def on_validation_epoch_end(self):
        for metric in self.validation_step_outputs[0].keys():
            avg_metric = self.aggregate_metric(self.validation_step_outputs, metric)
            self.metrics.setdefault(f'{metric}/val', []).append(avg_metric)
            self.log(f'{metric}/val', avg_metric, prog_bar=True)

        self.validation_step_outputs = []

    def on_test_epoch_end(self):
        for metric in self.test_step_outputs[0].keys():
            avg_metric = self.aggregate_metric(self.test_step_outputs, metric)
            self.metrics.setdefault(f'{metric}/test', []).append(avg_metric)
            self.log(f'{metric}/test', avg_metric, prog_bar=True)

        self.test_step_outputs = []

    def sample_chain(self, template_data, keep_frames=None):
        x = template_data['positions']

        node_mask = template_data['node_mask']
        node_sample_mask = template_data['node_sample_mask']

        center_of_mass_mask = ~node_sample_mask & node_mask
        center_of_mass_mask = torch.where(center_of_mass_mask.sum(dim=1, keepdim=True) == 0, torch.ones_like(center_of_mass_mask), center_of_mass_mask)
        center_of_mass_mask *= node_mask

        # Remove center of mass
        x_masked = x * center_of_mass_mask
        N = center_of_mass_mask.sum(1, keepdims=True)
        mean = torch.sum(x_masked, dim=1, keepdim=True) / N
        mean = mean * node_mask
        x = x - mean

        template_data['positions'] = x

        pred, chain = self.flow_matching.sample_chain(template_data, keep_frames=keep_frames)

        pred[:,:,:3] = pred[:,:,:3] + mean
        chain[:,:,:,:3] = chain[:,:,:,:3] + mean

        return pred, chain

    def configure_optimizers(self):
        return torch.optim.AdamW(self.flow_matching.parameters(), lr=self.lr, amsgrad=True, weight_decay=1e-12)

    def compute_best_validation_metrics(self):
        loss = self.metrics[f'validity_and_connectivity/val']
        best_epoch = np.argmax(loss)
        best_metrics = {
            metric_name: metric_values[best_epoch]
            for metric_name, metric_values in self.metrics.items()
            if metric_name.endswith('/val')
        }
        return best_metrics, best_epoch

    @staticmethod
    def aggregate_metric(step_outputs, metric):
        return torch.tensor([out[metric] for out in step_outputs]).mean()

# Main model export
MedusaFlow = MedusaFlowModel