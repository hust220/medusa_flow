import pytest
import os
import numpy as np
from rdkit import Chem

from src.apps.design2_app import Design2Mode
from src.utils import set_deterministic
from .test_utils import (
    get_random_pocket_ligand_pair, create_test_pocket_pdb, 
    create_simple_test_pocket, create_simple_test_ligand
)

# Test output directory
TEST_OUTPUT_DIR = './test/output/design2'
os.makedirs(TEST_OUTPUT_DIR, exist_ok=True)


class MockArgs:
    """Mock arguments class for testing"""
    def __init__(self, **kwargs):
        self.pocket = kwargs.get('pocket', None)
        self.ligand = kwargs.get('ligand', None)
        self.output = kwargs.get('output', None)
        self.model = kwargs.get('model', None)
        self.size = kwargs.get('size', '15')
        self.n_samples = kwargs.get('n_samples', 1)
        self.random_seed = kwargs.get('random_seed', 42)
        self.trajectory = kwargs.get('trajectory', None)
        self.steps = kwargs.get('steps', None)


@pytest.mark.slow
@pytest.mark.integration
def test_design2_with_database(device, set_deterministic_seed):
    """Test Design2Mode using real database data"""
    try:
        # Get random pocket-ligand pair from database
        data = get_random_pocket_ligand_pair(min_ligand_size=10, max_ligand_size=20)
        print(f"Selected complex: {data['name']} (ID: {data['id']})")
        print(f"Pocket size: {len(data['pocket_coords'])}")
        print(f"Ligand size: {len(data['ligand_coords'])}")
    except Exception as e:
        if "No suitable pocket-ligand pairs found" in str(e) or "Database error" in str(e):
            pytest.skip("Database not available or no suitable data")
        else:
            raise

    # Create test files
    pocket_file = os.path.join(TEST_OUTPUT_DIR, f"{data['name']}_pocket.pdb")
    output_file = os.path.join(TEST_OUTPUT_DIR, f"{data['name']}_design2_output.sdf")
    
    # Create pocket PDB file
    create_test_pocket_pdb(data['pocket_coords'], data['pocket_one_hot'], pocket_file)
    
    # Create mock arguments
    args = MockArgs(
        pocket=pocket_file,
        output=output_file,
        model=None,  # Auto-detect
        size=str(len(data['ligand_coords'])),  # Use original ligand size
        n_samples=2,
        random_seed=42
    )
    
    try:
        # Test Design2Mode
        print(f"\nTesting Design2Mode with {args.n_samples} samples...")
        mode = Design2Mode(device, args)
        mode.run()
        
        # Verify output file exists and contains molecules
        assert os.path.exists(output_file), f"Output file not created: {output_file}"
        
        # Read and verify SDF file
        supplier = Chem.SDMolSupplier(output_file)
        molecules = [mol for mol in supplier if mol is not None]
        
        assert len(molecules) == args.n_samples, f"Expected {args.n_samples} molecules, got {len(molecules)}"
        
        for i, mol in enumerate(molecules):
            assert mol.GetNumAtoms() > 0, f"Molecule {i} has no atoms"
            print(f"Generated molecule {i}: {mol.GetNumAtoms()} atoms, {mol.GetNumBonds()} bonds")
        
        print(f"✓ Design2Mode test passed: Generated {len(molecules)} molecules")
        print(f"Output saved to: {output_file}")
        
    except Exception as e:
        if "No matching checkpoint found" in str(e):
            pytest.skip("Model checkpoints not available")
        else:
            raise


@pytest.mark.integration
def test_design2_with_simple_data(device, set_deterministic_seed):
    """Test Design2Mode with simple synthetic data"""
    # Create simple test data
    pocket_coords, pocket_one_hot, pocket_edge_index, pocket_edge_attr = create_simple_test_pocket(n_residues=15)
    
    # Create test files
    pocket_file = os.path.join(TEST_OUTPUT_DIR, "simple_pocket.pdb")
    output_file = os.path.join(TEST_OUTPUT_DIR, "simple_design2_output.sdf")
    
    # Create pocket PDB file
    create_test_pocket_pdb(pocket_coords, pocket_one_hot, pocket_file)
    
    # Create mock arguments
    args = MockArgs(
        pocket=pocket_file,
        output=output_file,
        model=None,  # Auto-detect
        size='12',
        n_samples=1,
        random_seed=42
    )
    
    try:
        # Test Design2Mode
        print(f"\nTesting Design2Mode with simple synthetic data...")
        mode = Design2Mode(device, args)
        mode.run()
        
        # Verify output
        assert os.path.exists(output_file), f"Output file not created: {output_file}"
        
        # Read and verify SDF file
        supplier = Chem.SDMolSupplier(output_file)
        molecules = [mol for mol in supplier if mol is not None]
        
        assert len(molecules) == args.n_samples, f"Expected {args.n_samples} molecules, got {len(molecules)}"
        
        for i, mol in enumerate(molecules):
            assert mol.GetNumAtoms() > 0, f"Molecule {i} has no atoms"
            print(f"Generated molecule {i}: {mol.GetNumAtoms()} atoms, {mol.GetNumBonds()} bonds")
        
        print(f"✓ Design2Mode simple test passed")
        
    except Exception as e:
        if "No matching checkpoint found" in str(e):
            pytest.skip("Model checkpoints not available")
        else:
            raise


def test_design2_dataset_preparation(device):
    """Test Design2Mode dataset preparation without running inference"""
    # Create simple test data
    pocket_coords, pocket_one_hot, pocket_edge_index, pocket_edge_attr = create_simple_test_pocket(n_residues=10)
    
    # Create test files
    pocket_file = os.path.join(TEST_OUTPUT_DIR, "test_pocket_prep.pdb")
    output_file = os.path.join(TEST_OUTPUT_DIR, "test_prep_output.sdf")
    
    # Create pocket PDB file
    create_test_pocket_pdb(pocket_coords, pocket_one_hot, pocket_file)
    
    # Create mock arguments
    args = MockArgs(
        pocket=pocket_file,
        output=output_file,
        model="dummy_model.ckpt",  # Dummy model path to avoid auto-detection
        size='8',
        n_samples=1,
        random_seed=42
    )
    
    try:
        # Test only dataset preparation
        from src.apps.design2_app import Design2Mode
        
        # Mock the model loading to avoid requiring actual model files
        original_init = Design2Mode.__init__
        
        def mock_init(self, device, args):
            self.device = device
            self.args = args
            
            if self.args.random_seed is not None:
                set_deterministic(self.args.random_seed)
            
            self.args.size = int(self.args.size)
            
            # Only test dataset preparation
            self.dataset = self.prepare_dataset(self.args.pocket, self.args.size)
            assert self.dataset is not None, "Dataset preparation failed"
            assert len(self.dataset) > 0, "Dataset is empty"
            
            # Test dataset item
            item = self.dataset[0]
            assert 'one_hot' in item, "Dataset item missing one_hot"
            assert 'node_mask' in item, "Dataset item missing node_mask"
            assert 'node_sample_mask' in item, "Dataset item missing node_sample_mask"
            assert 'edge_index' in item, "Dataset item missing edge_index"
            assert 'edge_feat' in item, "Dataset item missing edge_feat"
            
            print(f"✓ Dataset preparation test passed")
            print(f"Dataset size: {len(self.dataset)}")
            print(f"Item keys: {list(item.keys())}")
        
        # Temporarily replace __init__
        Design2Mode.__init__ = mock_init
        
        try:
            mode = Design2Mode(device, args)
        finally:
            # Restore original __init__
            Design2Mode.__init__ = original_init
            
    except Exception as e:
        print(f"Dataset preparation test failed: {e}")
        raise


def test_design2_edge_features(device):
    """Test that Design2Mode properly handles edge features for 2D generation"""
    # Create simple test data
    pocket_coords, pocket_one_hot, pocket_edge_index, pocket_edge_attr = create_simple_test_pocket(n_residues=8)
    
    # Create test files
    pocket_file = os.path.join(TEST_OUTPUT_DIR, "edge_test_pocket.pdb")
    create_test_pocket_pdb(pocket_coords, pocket_one_hot, pocket_file)
    
    # Create mock arguments
    args = MockArgs(
        pocket=pocket_file,
        output="dummy_output.sdf",
        model="dummy_model.ckpt",
        size='6',
        n_samples=1,
        random_seed=42
    )
    
    try:
        from src.apps.design2_app import Design2Mode
        
        # Test dataset preparation to check edge features
        original_prepare = Design2Mode.prepare_dataset
        
        def mock_prepare_dataset(self, pocket_path, mol_size):
            dataset = original_prepare(self, pocket_path, mol_size)
            
            # Check dataset structure
            item = dataset[0]
            
            # Design2Mode should not have 'positions' (2D mode)
            assert 'positions' not in item, "Design2Mode should not have positions (2D mode)"
            
            # Should have edge features for bond prediction
            assert 'edge_feat' in item, "Design2Mode missing edge_feat"
            edge_feat = item['edge_feat']
            
            # Edge features should be bond-related (no distance features)
            from src import const
            expected_edge_dim = const.N_BOND_TYPES + 1  # bond types + is_no_bond
            assert edge_feat.shape[-1] == expected_edge_dim, \
                f"Expected edge_feat dim {expected_edge_dim}, got {edge_feat.shape[-1]}"
            
            print(f"✓ Edge features test passed")
            print(f"Edge feat shape: {edge_feat.shape}")
            print(f"Expected edge dim: {expected_edge_dim}")
            
            return dataset
        
        # Mock the full initialization
        original_init = Design2Mode.__init__
        
        def mock_init(self, device, args):
            self.device = device
            self.args = args
            self.args.size = int(self.args.size)
            self.prepare_dataset = lambda pocket_path, mol_size: mock_prepare_dataset(self, pocket_path, mol_size)
            self.dataset = self.prepare_dataset(self.args.pocket, self.args.size)
        
        Design2Mode.__init__ = mock_init
        
        try:
            mode = Design2Mode(device, args)
        finally:
            Design2Mode.__init__ = original_init
            
    except Exception as e:
        print(f"Edge features test failed: {e}")
        raise


if __name__ == "__main__":
    # Run basic tests
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("Running Design2Mode tests...")
    test_design2_dataset_preparation(device)
    test_design2_edge_features(device)
    print("All tests completed!")
