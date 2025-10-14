import pytest
import os
import subprocess
import tempfile
from .test_utils import create_simple_test_pocket, create_test_pocket_pdb, create_simple_test_ligand, create_test_ligand_sdf

# Test output directory
TEST_OUTPUT_DIR = './test/output/medusa_flow'
os.makedirs(TEST_OUTPUT_DIR, exist_ok=True)


def test_medusa_flow_help():
    """Test that medusa_flow.py shows help correctly"""
    result = subprocess.run(['python', 'medusa_flow.py', '--help'], 
                          capture_output=True, text=True, cwd='.')
    
    assert result.returncode == 0, f"Help command failed: {result.stderr}"
    assert 'usage: medusa_flow.py' in result.stdout
    assert '--mode {design3,docking,design2}' in result.stdout
    assert 'pocket' in result.stdout
    assert 'output' in result.stdout
    print("✓ Help command test passed")


def test_medusa_flow_argument_validation():
    """Test argument validation in medusa_flow.py"""
    
    # Test missing required arguments
    result = subprocess.run(['python', 'medusa_flow.py'], 
                          capture_output=True, text=True, cwd='.')
    assert result.returncode != 0, "Should fail with missing arguments"
    
    # Test invalid output extension
    result = subprocess.run(['python', 'medusa_flow.py', 'pocket.pdb', 'output.txt'], 
                          capture_output=True, text=True, cwd='.')
    assert result.returncode != 0, "Should fail with invalid output extension"
    assert 'must end with .sdf' in result.stderr
    
    print("✓ Argument validation test passed")


def test_medusa_flow_mode_selection():
    """Test mode class selection in medusa_flow.py"""
    
    # Create temporary test files
    pocket_coords, pocket_one_hot, _, _ = create_simple_test_pocket(n_residues=5)
    ligand_coords, ligand_one_hot, ligand_edge_index, ligand_edge_attr = create_simple_test_ligand(n_atoms=5)
    
    with tempfile.TemporaryDirectory() as temp_dir:
        pocket_file = os.path.join(temp_dir, 'test_pocket.pdb')
        ligand_file = os.path.join(temp_dir, 'test_ligand.sdf')
        
        create_test_pocket_pdb(pocket_coords, pocket_one_hot, pocket_file)
        create_test_ligand_sdf(ligand_coords, ligand_one_hot, ligand_edge_index, ligand_edge_attr, ligand_file)
        
        # Test docking mode without ligand (should fail)
        output_file = os.path.join(temp_dir, 'output.sdf')
        result = subprocess.run([
            'python', 'medusa_flow.py', 
            pocket_file, output_file,
            '--mode', 'docking'
        ], capture_output=True, text=True, cwd='.')
        
        assert result.returncode != 0, "Docking mode should fail without ligand"
        assert 'Ligand file is required for docking mode' in result.stderr
        
        # Test design3 mode with ligand (should show warning)
        result = subprocess.run([
            'python', 'medusa_flow.py', 
            pocket_file, ligand_file, output_file,
            '--mode', 'design3',
            '--model', 'dummy_model.ckpt'  # Use dummy model to avoid actual inference
        ], capture_output=True, text=True, cwd='.')
        
        # Should show warning about unused ligand file
        assert 'Warning: Ligand file' in result.stderr and 'not needed for design3 mode' in result.stderr
        
    print("✓ Mode selection test passed")


def test_get_mode_class():
    """Test the get_mode_class function"""
    import sys
    sys.path.append('.')
    
    from medusa_flow import get_mode_class
    from src.apps import Design3Mode, DockingMode, Design2Mode
    
    # Test valid modes
    assert get_mode_class('design3') == Design3Mode
    assert get_mode_class('docking') == DockingMode
    assert get_mode_class('design2') == Design2Mode
    
    # Test invalid mode
    assert get_mode_class('invalid_mode') is None
    
    print("✓ get_mode_class test passed")


def test_medusa_flow_integration_design3():
    """Integration test for design3 mode (without actual model inference)"""
    
    # Create test data
    pocket_coords, pocket_one_hot, _, _ = create_simple_test_pocket(n_residues=8)
    
    # Create test files
    pocket_file = os.path.join(TEST_OUTPUT_DIR, 'integration_pocket.pdb')
    output_file = os.path.join(TEST_OUTPUT_DIR, 'integration_design3_output.sdf')
    
    create_test_pocket_pdb(pocket_coords, pocket_one_hot, pocket_file)
    
    # Test command construction (will fail at model loading, but that's expected)
    result = subprocess.run([
        'python', 'medusa_flow.py', 
        pocket_file, output_file,
        '--mode', 'design3',
        '--size', '10',
        '--n_samples', '1',
        '--random_seed', '42',
        '--model', 'nonexistent_model.ckpt'  # Will fail at model loading
    ], capture_output=True, text=True, cwd='.')
    
    # Should fail at model loading (expected)
    assert result.returncode != 0
    # But should show that it got to the model loading stage
    assert 'Using specified model: nonexistent_model.ckpt' in result.stderr or \
           'No such file or directory' in result.stderr or \
           'FileNotFoundError' in result.stderr
    
    print("✓ Design3 integration test passed (failed at expected model loading stage)")


def test_medusa_flow_integration_docking():
    """Integration test for docking mode (without actual model inference)"""
    
    # Create test data
    pocket_coords, pocket_one_hot, _, _ = create_simple_test_pocket(n_residues=8)
    ligand_coords, ligand_one_hot, ligand_edge_index, ligand_edge_attr = create_simple_test_ligand(n_atoms=6)
    
    # Create test files
    pocket_file = os.path.join(TEST_OUTPUT_DIR, 'integration_pocket_dock.pdb')
    ligand_file = os.path.join(TEST_OUTPUT_DIR, 'integration_ligand.sdf')
    output_file = os.path.join(TEST_OUTPUT_DIR, 'integration_docking_output.sdf')
    
    create_test_pocket_pdb(pocket_coords, pocket_one_hot, pocket_file)
    create_test_ligand_sdf(ligand_coords, ligand_one_hot, ligand_edge_index, ligand_edge_attr, ligand_file)
    
    # Test command construction
    result = subprocess.run([
        'python', 'medusa_flow.py', 
        pocket_file, ligand_file, output_file,
        '--mode', 'docking',
        '--n_samples', '1',
        '--random_seed', '42',
        '--model', 'nonexistent_model.ckpt'  # Will fail at model loading
    ], capture_output=True, text=True, cwd='.')
    
    # Should fail at model loading (expected)
    assert result.returncode != 0
    # But should show that it got to the model loading stage
    assert 'Using specified model: nonexistent_model.ckpt' in result.stderr or \
           'No such file or directory' in result.stderr or \
           'FileNotFoundError' in result.stderr
    
    print("✓ Docking integration test passed (failed at expected model loading stage)")


def test_medusa_flow_pick_latest_integration():
    """Test that medusa_flow.py properly uses pick_latest when no model is specified"""
    
    # Create test data
    pocket_coords, pocket_one_hot, _, _ = create_simple_test_pocket(n_residues=5)
    
    # Create test files
    pocket_file = os.path.join(TEST_OUTPUT_DIR, 'pick_latest_pocket.pdb')
    output_file = os.path.join(TEST_OUTPUT_DIR, 'pick_latest_output.sdf')
    
    create_test_pocket_pdb(pocket_coords, pocket_one_hot, pocket_file)
    
    # Test without specifying model (should use pick_latest)
    result = subprocess.run([
        'python', 'medusa_flow.py', 
        pocket_file, output_file,
        '--mode', 'design3',
        '--size', '8',
        '--n_samples', '1'
    ], capture_output=True, text=True, cwd='.')
    
    # Should either find models or fail with "No matching checkpoint found"
    if result.returncode != 0:
        # Expected failure modes
        expected_errors = [
            'No matching checkpoint found',
            'Using model pattern',
            'FileNotFoundError',
            'No such file or directory'
        ]
        assert any(error in result.stderr for error in expected_errors), \
            f"Unexpected error: {result.stderr}"
        
        # Should show that it tried to use pick_latest
        assert 'Using model pattern' in result.stderr or 'No matching checkpoint found' in result.stderr
    
    print("✓ pick_latest integration test passed")


if __name__ == "__main__":
    print("Running medusa_flow.py integration tests...")
    
    test_medusa_flow_help()
    test_medusa_flow_argument_validation()
    test_get_mode_class()
    test_medusa_flow_mode_selection()
    test_medusa_flow_integration_design3()
    test_medusa_flow_integration_docking()
    test_medusa_flow_pick_latest_integration()
    
    print("All medusa_flow.py tests completed!")
