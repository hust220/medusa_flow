import pytest
import os
import numpy as np
import torch
from rdkit import Chem

from src.datasets.design_dist import DesignDist, merge_pocket_ligand_graphs_design_dist
from src.datasets.distance_discretization import discretize_distance_numpy, get_num_distance_bins
from .test_utils import (
    get_random_pocket_ligand_pair, create_simple_test_pocket, create_simple_test_ligand
)

# Test output directory
TEST_OUTPUT_DIR = './test/output/design_dist'
os.makedirs(TEST_OUTPUT_DIR, exist_ok=True)


@pytest.mark.integration
def test_design_dist_dataset_with_database(device):
    """Test DesignDist dataset using real database data"""
    try:
        # Get random pocket-ligand pair from database
        data = get_random_pocket_ligand_pair(min_ligand_size=8, max_ligand_size=15)
        print(f"Selected complex: {data['name']} (ID: {data['id']})")
        print(f"Pocket size: {len(data['pocket_coords'])}")
        print(f"Ligand size: {len(data['ligand_coords'])}")
    except Exception as e:
        if "No suitable pocket-ligand pairs found" in str(e) or "Database error" in str(e):
            pytest.skip("Database not available or no suitable data")
        else:
            raise

    # Test different discretization configurations
    discretizations = ['b12', 'b16', 'b8', 'b5']
    
    for discretization in discretizations:
        print(f"\nTesting DesignDist with discretization: {discretization}")
        
        # Create dataset
        dataset = DesignDist(
            device=device, 
            split='train', 
            table_name='moad_dataset',
            discretization=discretization
        )
        
        # Find the specific item by name
        item_found = False
        for idx in range(len(dataset)):
            item = dataset[idx]
            if item['name'] == data['name']:
                item_found = True
                
                # Verify dataset item structure
                assert 'positions' in item, "Missing positions"
                assert 'one_hot' in item, "Missing one_hot"
                assert 'edge_index' in item, "Missing edge_index"
                assert 'edge_feat' in item, "Missing edge_feat"
                assert 'edge_attr' in item, "Missing edge_attr"
                assert 'node_attr' in item, "Missing node_attr"
                assert 'node_mask' in item, "Missing node_mask"
                assert 'edge_mask' in item, "Missing edge_mask"
                assert 'node_sample_mask' in item, "Missing node_sample_mask"
                assert 'edge_sample_mask' in item, "Missing edge_sample_mask"
                
                # Verify data types
                assert item['edge_feat'].dtype == torch.long, f"edge_feat should be long, got {item['edge_feat'].dtype}"
                assert item['edge_attr'].dtype == torch.float, f"edge_attr should be float, got {item['edge_attr'].dtype}"
                
                # Verify shapes
                n_nodes = len(data['pocket_coords']) + len(data['ligand_coords'])
                n_edges = item['edge_index'].shape[0]
                
                assert item['positions'].shape[0] == n_nodes, f"Wrong number of nodes: {item['positions'].shape[0]} vs {n_nodes}"
                assert item['one_hot'].shape[0] == n_nodes, f"Wrong one_hot shape: {item['one_hot'].shape[0]} vs {n_nodes}"
                assert item['edge_feat'].shape == (n_edges, 1), f"Wrong edge_feat shape: {item['edge_feat'].shape}"
                assert item['edge_attr'].shape == (n_edges, 3), f"Wrong edge_attr shape: {item['edge_attr'].shape}"
                
                # Verify distance classes are valid
                max_class = get_num_distance_bins(discretization) - 1
                edge_feat_classes = item['edge_feat'].flatten()
                assert torch.all(edge_feat_classes >= 0), "Distance classes should be >= 0"
                assert torch.all(edge_feat_classes <= max_class), f"Distance classes should be <= {max_class}"
                
                # Verify edge_attr contains correct features [is_protein, is_protein_ligand, is_ligand]
                edge_attr_sum = item['edge_attr'].sum(dim=1)
                assert torch.allclose(edge_attr_sum, torch.ones(n_edges)), "Edge attributes should sum to 1"
                
                # Verify node sample mask (only ligand nodes should be sampled)
                node_sample_mask = item['node_sample_mask']
                n_p = len(data['pocket_coords'])
                assert torch.all(node_sample_mask[:n_p] == 0), "Pocket nodes should not be sampled"
                assert torch.all(node_sample_mask[n_p:] == 1), "Ligand nodes should be sampled"
                
                print(f"✓ DesignDist test passed for {discretization}")
                print(f"  - Nodes: {n_nodes}")
                print(f"  - Edges: {n_edges}")
                print(f"  - Distance classes range: {edge_feat_classes.min().item()} to {edge_feat_classes.max().item()}")
                break
        
        if not item_found:
            print(f"Warning: Could not find test item {data['name']} in dataset")


def test_design_dist_merge_function(device):
    """Test the merge function directly with synthetic data"""
    # Create simple test data
    pocket_coords, pocket_one_hot, pocket_edge_index, pocket_edge_attr = create_simple_test_pocket(n_residues=8)
    ligand_coords, ligand_one_hot, ligand_edge_index, ligand_edge_attr = create_simple_test_ligand(n_atoms=6)
    
    discretizations = ['b12', 'b8', 'b5']
    
    for discretization in discretizations:
        print(f"\nTesting merge function with discretization: {discretization}")
        
        # Test merge function
        merged_data = merge_pocket_ligand_graphs_design_dist(
            pocket_pos=pocket_coords,
            pocket_one_hot=pocket_one_hot,
            pocket_edge_index=pocket_edge_index,
            pocket_edge_attr=pocket_edge_attr,
            ligand_pos=ligand_coords,
            ligand_one_hot=ligand_one_hot,
            ligand_edge_index=ligand_edge_index,
            ligand_edge_attr=ligand_edge_attr,
            device=device,
            discretization=discretization
        )
        
        # Verify structure
        required_keys = ['positions', 'one_hot', 'edge_index', 'edge_feat', 'edge_attr', 
                        'node_attr', 'node_mask', 'edge_mask', 'node_sample_mask', 'edge_sample_mask']
        for key in required_keys:
            assert key in merged_data, f"Missing key: {key}"
        
        # Verify data types
        assert merged_data['edge_feat'].dtype == torch.long, f"edge_feat should be long, got {merged_data['edge_feat'].dtype}"
        assert merged_data['edge_attr'].dtype == torch.float, f"edge_attr should be float, got {merged_data['edge_attr'].dtype}"
        
        # Verify shapes
        n_p = len(pocket_coords)
        n_l = len(ligand_coords)
        n_nodes = n_p + n_l
        n_edges = merged_data['edge_index'].shape[0]
        
        assert merged_data['positions'].shape == (n_nodes, 3), f"Wrong positions shape: {merged_data['positions'].shape}"
        assert merged_data['one_hot'].shape[0] == n_nodes, f"Wrong one_hot shape: {merged_data['one_hot'].shape}"
        assert merged_data['edge_feat'].shape == (n_edges, 1), f"Wrong edge_feat shape: {merged_data['edge_feat'].shape}"
        assert merged_data['edge_attr'].shape == (n_edges, 3), f"Wrong edge_attr shape: {merged_data['edge_attr'].shape}"
        
        # Verify distance classes are valid
        max_class = get_num_distance_bins(discretization) - 1
        edge_feat_classes = merged_data['edge_feat'].flatten()
        assert torch.all(edge_feat_classes >= 0), "Distance classes should be >= 0"
        assert torch.all(edge_feat_classes <= max_class), f"Distance classes should be <= {max_class}"
        
        # Verify node sample mask (only ligand nodes should be sampled)
        node_sample_mask = merged_data['node_sample_mask']
        assert torch.all(node_sample_mask[:n_p] == 0), "Pocket nodes should not be sampled"
        assert torch.all(node_sample_mask[n_p:] == 1), "Ligand nodes should be sampled"
        
        # Verify edge sample mask
        edge_sample_mask = merged_data['edge_sample_mask']
        assert edge_sample_mask.sum() > 0, "Some edges should be sampled"
        
        # Verify edge attributes sum to 1
        edge_attr_sum = merged_data['edge_attr'].sum(dim=1)
        assert torch.allclose(edge_attr_sum, torch.ones(n_edges)), "Edge attributes should sum to 1"
        
        print(f"✓ Merge function test passed for {discretization}")
        print(f"  - Nodes: {n_nodes} (pocket: {n_p}, ligand: {n_l})")
        print(f"  - Edges: {n_edges}")
        print(f"  - Sampled edges: {edge_sample_mask.sum().item()}")


def test_design_dist_coords_only_mode(device):
    """Test coords_only mode functionality"""
    # Create simple test data
    pocket_coords, pocket_one_hot, pocket_edge_index, pocket_edge_attr = create_simple_test_pocket(n_residues=6)
    ligand_coords, ligand_one_hot, ligand_edge_index, ligand_edge_attr = create_simple_test_ligand(n_atoms=4)
    
    print("\nTesting coords_only mode...")
    
    # Test normal mode
    merged_data_normal = merge_pocket_ligand_graphs_design_dist(
        pocket_pos=pocket_coords,
        pocket_one_hot=pocket_one_hot,
        pocket_edge_index=pocket_edge_index,
        pocket_edge_attr=pocket_edge_attr,
        ligand_pos=ligand_coords,
        ligand_one_hot=ligand_one_hot,
        ligand_edge_index=ligand_edge_index,
        ligand_edge_attr=ligand_edge_attr,
        device=device,
        coords_only=False,
        discretization='b12'
    )
    
    # Test coords_only mode
    merged_data_coords_only = merge_pocket_ligand_graphs_design_dist(
        pocket_pos=pocket_coords,
        pocket_one_hot=pocket_one_hot,
        pocket_edge_index=pocket_edge_index,
        pocket_edge_attr=pocket_edge_attr,
        ligand_pos=ligand_coords,
        ligand_one_hot=ligand_one_hot,
        ligand_edge_index=ligand_edge_index,
        ligand_edge_attr=ligand_edge_attr,
        device=device,
        coords_only=True,
        discretization='b12'
    )
    
    # Verify both modes work
    assert merged_data_normal['one_hot'].shape == merged_data_coords_only['one_hot'].shape, "One-hot shapes should be the same"
    assert merged_data_normal['edge_feat'].shape == merged_data_coords_only['edge_feat'].shape, "Edge feat shapes should be the same"
    
    print("✓ Coords_only mode test passed")


def test_design_dist_distance_discretization():
    """Test distance discretization functionality"""
    # Test different distance values
    test_distances = [0.0, 2.0, 5.0, 8.0, 12.0, 20.0, 50.0, 100.0, 150.0]
    discretizations = ['b12', 'b16', 'b8', 'b5']
    
    for discretization in discretizations:
        print(f"\nTesting distance discretization with {discretization}")
        max_class = get_num_distance_bins(discretization) - 1
        
        for distance in test_distances:
            distance_class = discretize_distance_numpy(distance, discretization)
            assert 0 <= distance_class <= max_class, f"Distance class {distance_class} out of range [0, {max_class}] for distance {distance}"
            
        print(f"✓ Distance discretization test passed for {discretization}")
        print(f"  - Valid distance classes: 0 to {max_class}")
        print(f"  - Tested {len(test_distances)} different distances")


def test_design_dist_dataset_properties():
    """Test dataset class properties"""
    # Test default discretization
    dataset = DesignDist()
    assert dataset.discretization == 'b12', f"Default discretization should be 'b12', got {dataset.discretization}"
    
    # Test custom discretization
    dataset_custom = DesignDist(discretization='b8')
    assert dataset_custom.discretization == 'b8', f"Custom discretization should be 'b8', got {dataset_custom.discretization}"
    
    # Test class properties
    assert DesignDist.node_nf == 23, f"node_nf should be 23, got {DesignDist.node_nf}"
    assert DesignDist.edge_nf == 1, f"edge_nf should be 1, got {DesignDist.edge_nf}"
    assert DesignDist.node_attr_nf == 1, f"node_attr_nf should be 1, got {DesignDist.node_attr_nf}"
    assert DesignDist.edge_attr_nf == 3, f"edge_attr_nf should be 3, got {DesignDist.edge_attr_nf}"
    
    print("✓ Dataset properties test passed")


def test_design_dist_edge_connectivity(device):
    """Test edge connectivity patterns"""
    # Create simple test data
    pocket_coords, pocket_one_hot, pocket_edge_index, pocket_edge_attr = create_simple_test_pocket(n_residues=4)
    ligand_coords, ligand_one_hot, ligand_edge_index, ligand_edge_attr = create_simple_test_ligand(n_atoms=3)
    
    merged_data = merge_pocket_ligand_graphs_design_dist(
        pocket_pos=pocket_coords,
        pocket_one_hot=pocket_one_hot,
        pocket_edge_index=pocket_edge_index,
        pocket_edge_attr=pocket_edge_attr,
        ligand_pos=ligand_coords,
        ligand_one_hot=ligand_one_hot,
        ligand_edge_index=ligand_edge_index,
        ligand_edge_attr=ligand_edge_attr,
        device=device,
        discretization='b12'
    )
    
    edge_index = merged_data['edge_index']
    edge_attr = merged_data['edge_attr']
    n_p = len(pocket_coords)
    n_l = len(ligand_coords)
    
    # Count different edge types
    protein_edges = torch.all(edge_attr == torch.tensor([1.0, 0.0, 0.0]), dim=1)
    cross_edges = torch.all(edge_attr == torch.tensor([0.0, 1.0, 0.0]), dim=1)
    ligand_edges = torch.all(edge_attr == torch.tensor([0.0, 0.0, 1.0]), dim=1)
    
    print(f"\nEdge connectivity analysis:")
    print(f"  - Protein internal edges: {protein_edges.sum().item()}")
    print(f"  - Cross edges (protein-ligand): {cross_edges.sum().item()}")
    print(f"  - Ligand internal edges: {ligand_edges.sum().item()}")
    
    # Verify expected edge counts
    expected_protein_edges = pocket_edge_index.shape[1]
    expected_cross_edges = n_p * n_l * 2  # bidirectional
    expected_ligand_edges = n_l * (n_l - 1) * 2  # fully connected, bidirectional
    
    assert protein_edges.sum().item() == expected_protein_edges, f"Expected {expected_protein_edges} protein edges, got {protein_edges.sum().item()}"
    assert cross_edges.sum().item() == expected_cross_edges, f"Expected {expected_cross_edges} cross edges, got {cross_edges.sum().item()}"
    assert ligand_edges.sum().item() == expected_ligand_edges, f"Expected {expected_ligand_edges} ligand edges, got {ligand_edges.sum().item()}"
    
    print("✓ Edge connectivity test passed")


if __name__ == "__main__":
    # Run basic tests
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("Running DesignDist tests...")
    test_design_dist_merge_function(device)
    test_design_dist_coords_only_mode(device)
    test_design_dist_distance_discretization()
    test_design_dist_dataset_properties()
    test_design_dist_edge_connectivity(device)
    print("All tests completed!")
