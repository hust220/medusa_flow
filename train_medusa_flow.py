import argparse
import os
import sys
import yaml
import torch
import wandb

from datetime import datetime
from pytorch_lightning import Trainer, callbacks, loggers

from src.const import N_ATOM_TYPES, N_RESIDUE_TYPES
from src.lightning1 import MedusaFlowModel
from src.utils import disable_rdkit_logging, set_deterministic, Logger, parse_args_with_config
from src.datasets import DockingDataset, Design3Dataset, Design2Dataset
from src.datasets.docking_dist import DockingDist
from src.datasets.config import DATASET_CONFIGS
from src.cfm3d import CFM3D
from src.dfm import DFM

def find_last_checkpoint(checkpoints_dir):
    epoch2fname = [
        (int(fname.split('=')[1].split('.')[0]), fname)
        for fname in os.listdir(checkpoints_dir)
        if fname.endswith('.ckpt') and '=' in fname
    ]
    latest_fname = max(epoch2fname, key=lambda t: t[0])[1]
    return os.path.join(checkpoints_dir, latest_fname)

def init_wandb(args, project_name, experiment):
    """Initialize wandb logging and authentication"""
    # Login to wandb using API key from file
    wandb_api_key_file = "wandb_api_key.txt"
    if os.path.exists(wandb_api_key_file):
        try:
            with open(wandb_api_key_file, 'r') as f:
                api_key = f.read().strip()
            os.environ['WANDB_API_KEY'] = api_key
            wandb.login(key=api_key, relogin=True)
            print("Successfully logged in to wandb")
        except Exception as e:
            print(f"Warning: Failed to login to wandb: {e}")
    else:
        print(f"Warning: {wandb_api_key_file} not found. Please ensure wandb is logged in manually.")
    
    # Setup logger based on wandb preference
    if args.no_wandb:
        wandb_logger = None
        print("WandB logging disabled")
    else:
        logger_kwargs = {
            'save_dir': args.logs,
            'project': project_name,
            'name': experiment,
            'id': experiment,
            'resume': 'must' if args.resume is not None else 'allow',
        }
        if args.wandb_entity is not None:
            logger_kwargs['entity'] = args.wandb_entity
        
        wandb_logger = loggers.WandbLogger(**logger_kwargs)
    
    return wandb_logger

def main(args):
    start_time = datetime.now().strftime('date%d-%m_time%H-%M-%S.%f')
    run_name = f'{args.exp_name}_bs{args.batch_size}_{start_time}'
    # run_name = f'{os.path.splitext(os.path.basename(args.config))[0]}_{pwd.getpwuid(os.getuid())[0]}_{args.exp_name}_bs{args.batch_size}_{start_time}'
    experiment = run_name if args.resume is None else args.resume
    checkpoints_dir = os.path.join(args.checkpoints, experiment)
    os.makedirs(os.path.join(args.logs, "general_logs", experiment),exist_ok=True)
    # Don't redirect stderr to avoid wandb compatibility issues
    sys.stdout = Logger(logpath=os.path.join(args.logs, "general_logs", experiment, f'log.log'), syspart=sys.stdout)

    os.makedirs(checkpoints_dir, exist_ok=True)
    os.makedirs(args.logs, exist_ok=True)

    set_deterministic(args.seed)
    torch_device = 'cuda:0' if args.device == 'gpu' else 'cpu'
    
    # Initialize wandb logging
    wandb_logger = init_wandb(args, 'medusa_flow', experiment)

    datasets_dict = {
        'docking': (DockingDataset, CFM3D),
        'design3': (Design3Dataset, CFM3D),
        'design2': (Design2Dataset, CFM3D),
        'docking_dist': (DockingDist, DFM),
    }

    # Convert Namespace to dict for **args unpacking
    args_dict = vars(args)
    # Remove non-serializable objects before passing to MedusaFlowModel
    if 'config' in args_dict:
        del args_dict['config']
    
    args_dict['device'] = torch_device
    args_dict['torch_device'] = torch_device
    dataset_class, model_class = datasets_dict[args.dataset]
    args_dict['dataset_class'] = dataset_class
    args_dict['model_class'] = model_class
    
    # Get dataset configuration from DATASET_CONFIGS
    dataset_config = DATASET_CONFIGS[args.dataset]
    
    # Add dataset config parameters to args_dict
    for key, value in dataset_config.items():
        args_dict[key] = value
    
    medusa_flow_model = MedusaFlowModel(**args_dict)

    checkpoint_callback = callbacks.ModelCheckpoint(
        dirpath=checkpoints_dir,
        filename=experiment + '_{epoch:02d}',
        monitor='loss/val',
        save_top_k=-1,
        every_n_epochs=1,
        save_last=True,
    )
    # Convert device to accelerator format
    accelerator = 'cuda' if 'cuda' in args.device else 'cpu'
    
    trainer = Trainer(
        max_epochs=args.n_epochs,
        logger=wandb_logger,
        callbacks=checkpoint_callback,
        accelerator=accelerator,
        devices=1,
        num_sanity_val_steps=0,
        enable_progress_bar=args.enable_progress_bar,
    )

    if args.resume is None:
        last_checkpoint = None
    else:
        last_checkpoint = find_last_checkpoint(checkpoints_dir)
        print(f'Training will be resumed from the latest checkpoint {last_checkpoint}')

    print('Start training')
    trainer.fit(model=medusa_flow_model, ckpt_path=last_checkpoint)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='MedusaFlow')
    p.add_argument('--config', type=argparse.FileType(mode='r'), default='configs/train_moad.yml')
    p.add_argument('--checkpoints', action='store', type=str, default='checkpoints')
    p.add_argument('--logs', action='store', type=str, default='logs')
    p.add_argument('--device', action='store', type=str, default='cpu')
    p.add_argument('--log_iterations', action='store', type=str, default=20)

    p.add_argument('--exp_name', type=str, default='YourName')
    p.add_argument('--model', type=str, default='egnn_dynamics',help='our_dynamics | schnet | simple_dynamics | kernel_dynamics | egnn_dynamics |gnn_dynamics')

    # Flow matching parameters
    p.add_argument('--flow_matching_steps', type=int, default=500)
    p.add_argument('--flow_matching_sigma', type=float, default=0.1, help='noise level for flow matching')
    p.add_argument('--time_sampling_power', type=float, default=0.0, help='power for time sampling weights')
    
    # DFM (Discrete Flow Matching) parameters
    p.add_argument('--scheduler_type', type=str, default='square', help='scheduler type: linear | square')
    p.add_argument('--learning_rate', type=float, default=1e-2, help='learning rate for DFM')

    # Training parameters
    p.add_argument('--n_epochs', type=int, default=200)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--test_epochs', type=int, default=20)
    p.add_argument('--n_stability_samples', type=int, default=500,help='Number of samples to compute the stability')
    
    # EGNN parameters
    p.add_argument('--n_layers', type=int, default=6,   help='number of layers')
    p.add_argument('--nf', type=int, default=64,  help='hidden features')
    p.add_argument('--activation', type=str, default='silu', help='activation function')
    p.add_argument('--attention', type=eval, default=True, help='use attention in the EGNN')
    p.add_argument('--norm_constant', type=float, default=1,help='diff/(|diff| + norm_constant)')

    p.add_argument('--normalization_factor', type=float, default=1,help="Normalize the sum aggregation of EGNN")
    p.add_argument('--aggregation_method', type=str, default='sum', help='"sum" or "mean"')
    p.add_argument('--normalization', type=str, default='batch_norm', help='batch_norm')
    
    # Data processing parameters
    p.add_argument('--data_augmentation', type=eval, default=False, help='use attention in the EGNN')
    p.add_argument('--center_of_mass', type=str, default='fragments', help='Where to center the data: fragments | anchors')
    p.add_argument('--normalize_factors', type=eval, default=[1, 4, 1], help='normalize factors for [x, categorical, integer]')
    
    # Dataset parameters
    p.add_argument('--dataset', type=str, default='docking', help='docking | design3 | design2 | docking_dist')
    p.add_argument('--table_name', type=str, default='moad_dataset', help='database table name')
    p.add_argument('--discretization', type=str, default='b12', help='distance discretization scheme for docking_dist')
    
    # Logging parameters
    p.add_argument('--wandb_entity', type=str, default=None, help='Entity (project) name')
    p.add_argument('--no_wandb', action='store_true', help='Disable wandb logging')
    p.add_argument('--enable_progress_bar', action='store_true', help='Enable progress bar')
    p.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    p.add_argument('--seed', type=int, default=42, help='Random seed')
    p.add_argument('--centering', type=eval, default=False, help='Center the data')
    p.add_argument('--bidirectional', type=eval, default=False, help='Bidirectional EGNN')

    disable_rdkit_logging()

    args = parse_args_with_config(p)
    main(args=args)
