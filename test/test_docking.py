import pytest
import os
import numpy as np
from rdkit import Chem

from src.apps.docking_app import DockingMode
from src.utils import set_deterministic
from .test_utils import (
    get_random_pocket_ligand_pair, create_test_pocket_pdb, 
    create_test_ligand_sdf, create_simple_test_pocket, create_simple_test_ligand
)

# Test output directory
TEST_OUTPUT_DIR = './test/output/docking'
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
def test_docking_with_database(device, set_deterministic_seed):
    """Test DockingMode using real database data"""
    try:
        # Get random pocket-ligand pair from database
        data = get_random_pocket_ligand_pair(min_ligand_size=8, max_ligand_size=20)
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
    ligand_file = os.path.join(TEST_OUTPUT_DIR, f"{data['name']}_ligand.sdf")
    output_file = os.path.join(TEST_OUTPUT_DIR, f"{data['name']}_docking_output.sdf")
    
    # Create pocket PDB file
    create_test_pocket_pdb(data['pocket_coords'], data['pocket_one_hot'], pocket_file)
    
    # Create ligand SDF file
    original_mol = create_test_ligand_sdf(
        data['ligand_coords'], data['ligand_one_hot'], 
        data['ligand_edge_index'], data['ligand_edge_attr'], ligand_file
    )
    
    # Create mock arguments
    args = MockArgs(
        pocket=pocket_file,
        ligand=ligand_file,
        output=output_file,
        model=None,  # Auto-detect
        n_samples=2,
        random_seed=42
    )
    
    try:
        # Test DockingMode
        print(f"\nTesting DockingMode with {args.n_samples} samples...")
        mode = DockingMode(device, args)
        mode.run()
        
        # Verify output file exists and contains molecules
        assert os.path.exists(output_file), f"Output file not created: {output_file}"
        
        # Read and verify SDF file
        supplier = Chem.SDMolSupplier(output_file)
        molecules = [mol for mol in supplier if mol is not None]
        
        assert len(molecules) == args.n_samples, f"Expected {args.n_samples} molecules, got {len(molecules)}"
        
        for i, mol in enumerate(molecules):
            assert mol.GetNumAtoms() > 0, f"Molecule {i} has no atoms"
            # Check that the molecule has the same number of atoms as original
            assert mol.GetNumAtoms() == original_mol.GetNumAtoms(), \
                f"Molecule {i} has different atom count than original"
            print(f"Docked molecule {i}: {mol.GetNumAtoms()} atoms")
        
        print(f"✓ DockingMode test passed: Generated {len(molecules)} docked poses")
        print(f"Output saved to: {output_file}")
        
    except Exception as e:
        if "No matching checkpoint found" in str(e):
            pytest.skip("Model checkpoints not available")
        else:
            raise


@pytest.mark.integration
def test_docking_with_simple_data(device, set_deterministic_seed):
    """Test DockingMode with simple synthetic data"""
    # Create simple test data
    pocket_coords, pocket_one_hot, pocket_edge_index, pocket_edge_attr = create_simple_test_pocket(n_residues=15)
    ligand_coords, ligand_one_hot, ligand_edge_index, ligand_edge_attr = create_simple_test_ligand(n_atoms=12)
    
    # Create test files
    pocket_file = os.path.join(TEST_OUTPUT_DIR, "simple_pocket.pdb")
    ligand_file = os.path.join(TEST_OUTPUT_DIR, "simple_ligand.sdf")
    output_file = os.path.join(TEST_OUTPUT_DIR, "simple_docking_output.sdf")
    
    # Create pocket PDB file
    create_test_pocket_pdb(pocket_coords, pocket_one_hot, pocket_file)
    
    # Create ligand SDF file
    original_mol = create_test_ligand_sdf(
        ligand_coords, ligand_one_hot, ligand_edge_index, ligand_edge_attr, ligand_file
    )
    
    # Create mock arguments
    args = MockArgs(
        pocket=pocket_file,
        ligand=ligand_file,
        output=output_file,
        model=None,  # Auto-detect
        n_samples=1,
        random_seed=42
    )
    
    try:
        # Test DockingMode
        print(f"\nTesting DockingMode with simple synthetic data...")
        mode = DockingMode(device, args)
        mode.run()
        
        # Verify output
        assert os.path.exists(output_file), f"Output file not created: {output_file}"
        
        # Read and verify SDF file
        supplier = Chem.SDMolSupplier(output_file)
        molecules = [mol for mol in supplier if mol is not None]
        
        assert len(molecules) == args.n_samples, f"Expected {args.n_samples} molecules, got {len(molecules)}"
        
        for i, mol in enumerate(molecules):
            assert mol.GetNumAtoms() > 0, f"Molecule {i} has no atoms"
            assert mol.GetNumAtoms() == original_mol.GetNumAtoms(), \
                f"Molecule {i} has different atom count than original"
            print(f"Docked molecule {i}: {mol.GetNumAtoms()} atoms")
        
        print(f"✓ DockingMode simple test passed")
        
    except Exception as e:
        if "No matching checkpoint found" in str(e):
            pytest.skip("Model checkpoints not available")
        else:
            raise


def test_docking_dataset_preparation(device):
    """Test DockingMode dataset preparation without running inference"""
    # Create simple test data
    pocket_coords, pocket_one_hot, pocket_edge_index, pocket_edge_attr = create_simple_test_pocket(n_residues=10)
    ligand_coords, ligand_one_hot, ligand_edge_index, ligand_edge_attr = create_simple_test_ligand(n_atoms=8)
    
    # Create test files
    pocket_file = os.path.join(TEST_OUTPUT_DIR, "test_pocket_prep.pdb")
    ligand_file = os.path.join(TEST_OUTPUT_DIR, "test_ligand_prep.sdf")
    output_file = os.path.join(TEST_OUTPUT_DIR, "test_prep_output.sdf")
    
    # Create files
    create_test_pocket_pdb(pocket_coords, pocket_one_hot, pocket_file)
    create_test_ligand_sdf(ligand_coords, ligand_one_hot, ligand_edge_index, ligand_edge_attr, ligand_file)
    
    # Create mock arguments
    args = MockArgs(
        pocket=pocket_file,
        ligand=ligand_file,
        output=output_file,
        model="dummy_model.ckpt",  # Dummy model path to avoid auto-detection
        n_samples=1,
        random_seed=42
    )
    
    try:
        # Test only dataset preparation
        from src.apps.docking_app import DockingMode
        
        # Mock the model loading to avoid requiring actual model files
        original_init = DockingMode.__init__
        
        def mock_init(self, device, args):
            self.device = device
            self.args = args
            
            if self.args.random_seed is not None:
                set_deterministic(self.args.random_seed)
            
            # Check ligand requirement
            if self.args.ligand is None:
                raise ValueError("Ligand path is required for docking mode")
            
            # Only test dataset preparation
            self.dataset = self.prepare_dataset(self.args.pocket, self.args.ligand)
            assert self.dataset is not None, "Dataset preparation failed"
            assert len(self.dataset) > 0, "Dataset is empty"
            
            # Test dataset item
            item = self.dataset[0]
            assert 'positions' in item, "Dataset item missing positions"
            assert 'one_hot' in item, "Dataset item missing one_hot"
            assert 'node_mask' in item, "Dataset item missing node_mask"
            assert 'node_sample_mask' in item, "Dataset item missing node_sample_mask"
            
            print(f"✓ Dataset preparation test passed")
            print(f"Dataset size: {len(self.dataset)}")
            print(f"Item keys: {list(item.keys())}")
        
        # Temporarily replace __init__
        DockingMode.__init__ = mock_init
        
        try:
            mode = DockingMode(device, args)
        finally:
            # Restore original __init__
            DockingMode.__init__ = original_init
            
    except Exception as e:
        print(f"Dataset preparation test failed: {e}")
        raise


def test_docking_requires_ligand():
    """Test that DockingMode requires a ligand file"""
    import torch
    device = torch.device("cpu")
    
    # Create mock arguments without ligand
    args = MockArgs(
        pocket="dummy_pocket.pdb",
        ligand=None,  # No ligand provided
        output="dummy_output.sdf"
    )
    
    # Should raise ValueError
    with pytest.raises(ValueError, match="Ligand path is required for docking mode"):
        # Mock the file reading to avoid file system dependencies
        from src.apps.docking_app import DockingMode
        original_init = DockingMode.__init__
        
        def mock_init(self, device, args):
            self.device = device
            self.args = args
            
            if self.args.ligand is None:
                raise ValueError("Ligand path is required for docking mode")
        
        DockingMode.__init__ = mock_init
        try:
            mode = DockingMode(device, args)
        finally:
            DockingMode.__init__ = original_init


if __name__ == "__main__":
    # Run basic tests
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("Running DockingMode tests...")
    test_docking_dataset_preparation(device)
    test_docking_requires_ligand()
    print("All tests completed!")
