import numpy as np
import torch
import time
from rdkit import Chem
from tqdm import tqdm

from .. import const
from ..lightning import MedusaFlowModel
from ..utils import FoundNaNException, set_deterministic, pick_latest
from ..datasets import get_dataloader, collate
from ..datasets.design2 import merge_pocket_ligand_graphs_design2
from .utils import read_pocket, create_simple_dataset
from .molecule_builders import build_molecules_design2

class Design2Mode:
    """Design2 mode: generate new molecules based on existing ligand"""
    
    def __init__(self, device, args):
        self.device = device
        self.args = args
        
        # Initialize random seed
        if self.args.random_seed is not None:
            set_deterministic(self.args.random_seed)

        print(f'Will generate compounds with {self.args.size} atoms')
        
        # Setup for design2 mode
        self.args.size = int(self.args.size)
        
        # Auto-detect model if not provided
        if self.args.model is None:
            import os
            project_root = os.path.join(os.path.dirname(__file__), '..', '..')
            patterns = [f"{project_root}/models/*design2*/*.ckpt"]
            print(f"Using model pattern: {patterns}")
            self.args.model = pick_latest(patterns)
        
        print(f"Using model: {self.args.model}")
        
        # Load model (expensive operation, do once)
        self.medusa_flow_model = MedusaFlowModel.load_from_checkpoint(self.args.model, map_location=self.device).eval().to(self.device)

        # Prepare dataset (expensive operation, do once)
        self.dataset = self.prepare_dataset(self.args.pocket, self.args.size)
        if self.dataset is None:
            raise ValueError("Failed to prepare dataset")

        # Create dataloader (can be reused)
        self.dataloader = get_dataloader(self.dataset, batch_size=1, collate_fn=collate)
    
    def run(self):
        # Sampling
        print('Sampling...')
        bar = tqdm(total=self.args.n_samples*len(self.dataset), desc='Sampling', unit='molecule')

        for data in self.dataloader:
            start_time = time.time()
            name = data['name'][0]
            imol = 0

            while imol < self.args.n_samples:
                bar.set_postfix({'Generated': imol})

                try:
                    pred, chain, pred_edge, chain_edge = self.medusa_flow_model.sample_chain(
                        data, keep_frames=50, steps=self.args.steps
                    )
                except FoundNaNException:
                    continue

                node_mask = data['node_mask']
                node_sample_mask = data['node_sample_mask']

                for i in range(len(pred)):
                    node_length = int(node_mask[i].sum())
                    ligand_length = int(node_sample_mask[i].sum())
                    pocket_length = node_length - ligand_length
                    print('pocket_length, ligand_length:', pocket_length, ligand_length)
                    # Use only ligand atom channels in the last dimension
                    hi = pred[i, pocket_length:node_length, -const.N_ATOM_TYPES:]
                    
                    # Build molecule using design2 method with edge information
                    mol = build_molecules_design2(
                        hi,
                        data['edge_index'][i],
                        data['edge_mask'][i] if 'edge_mask' in data else None,
                        pred_edge[i],
                        pocket_length,
                        ligand_length
                    )

                # Design2Mode doesn't record trajectories

                # Save molecule directly to SDF file
                if mol is not None:
                    if imol == 0:
                        Chem.MolToMolFile(mol, self.args.output)
                    else:
                        with Chem.SDWriter(self.args.output, append=True) as writer:
                            writer.write(mol)

                imol += 1
                bar.update(1)

            tqdm.write(f'Finished sampling for {name}')
            tqdm.write(f'Generated molecules: {imol}')
            tqdm.write(f'Output file: {self.args.output}')
            tqdm.write(f'Duration: {time.time() - start_time}')
    
    def prepare_dataset(self, pocket_path, mol_size):
        pocket_data = read_pocket(pocket_path)
        if pocket_data is None:
            return None
        
        pocket_pos, pocket_one_hot, pocket_edge_index, pocket_edge_attr = pocket_data
        
        # Design2 mode: create empty ligand data for generation (NumPy arrays expected by merge function)
        # We'll generate the ligand from scratch based on the pocket
        ligand_pos = np.zeros((mol_size, 3), dtype=np.float32)
        ligand_one_hot = np.zeros((mol_size, const.N_ATOM_TYPES), dtype=np.float32)
        ligand_edge_index = np.zeros((2, 0), dtype=np.int64)
        ligand_edge_attr = np.zeros((0, const.N_BOND_TYPES), dtype=np.float32)
        
        merged_data = merge_pocket_ligand_graphs_design2(
            pocket_pos=pocket_pos,
            pocket_one_hot=pocket_one_hot,
            pocket_edge_index=pocket_edge_index,
            pocket_edge_attr=pocket_edge_attr,
            ligand_pos=ligand_pos,
            ligand_one_hot=ligand_one_hot,
            ligand_edge_index=ligand_edge_index,
            ligand_edge_attr=ligand_edge_attr,
            device=self.device
        )
        
        return create_simple_dataset(merged_data, self.device)
