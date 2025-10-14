import os
import numpy as np
import random
import pickle
from rdkit import Chem
from src.db_utils import db_connection


def get_random_pocket_ligand_pair(min_pocket_size=10, max_pocket_size=50, 
                                min_ligand_size=8, max_ligand_size=25, split='train'):
    """Get a random pocket-ligand pair from the database for testing"""
    try:
        with db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, name, 
                    pocket_one_hot, pocket_edge_index, pocket_edge_attr, pocket_coords,
                    ligand_one_hot, ligand_edge_index, ligand_edge_attr, ligand_coords
                FROM moad_dataset
                WHERE split = %s 
                  AND pocket_size >= %s AND pocket_size <= %s
                  AND ligand_size >= %s AND ligand_size <= %s
                  AND pocket_nedges > 2 AND ligand_nedges > 2
                ORDER BY RANDOM()
                LIMIT 1
            """, (split, min_pocket_size, max_pocket_size, min_ligand_size, max_ligand_size))
            
            result = cursor.fetchone()
            cursor.close()
            
            if not result:
                raise ValueError("No suitable pocket-ligand pairs found in database")
            
            return {
                'id': result[0],
                'name': result[1],
                'pocket_one_hot': pickle.loads(result[2]),
                'pocket_edge_index': pickle.loads(result[3]),
                'pocket_edge_attr': pickle.loads(result[4]),
                'pocket_coords': pickle.loads(result[5]),
                'ligand_one_hot': pickle.loads(result[6]),
                'ligand_edge_index': pickle.loads(result[7]),
                'ligand_edge_attr': pickle.loads(result[8]),
                'ligand_coords': pickle.loads(result[9])
            }
    except Exception as e:
        raise ValueError(f"Database error: {str(e)}")


def create_test_pocket_pdb(pocket_coords, pocket_one_hot, output_file):
    """Create a test PDB file from pocket coordinates and one-hot encoding"""
    from src import const
    
    idx2residue = const.IDX2RESIDUE
    
    with open(output_file, 'w') as f:
        f.write("HEADER    TEST POCKET STRUCTURE\n")
        f.write("MODEL     1\n")
        
        for i, (coords, one_hot) in enumerate(zip(pocket_coords, pocket_one_hot)):
            # Get residue type from one-hot encoding
            residue_idx = np.argmax(one_hot)
            residue_type = idx2residue.get(residue_idx, 'UNK')
            
            # Write CA atom (pocket uses CA atoms)
            f.write(
                "ATOM  {serial:5d} {atom_type:4s} {res_type:3s} A{residue_num:4d}    {x:8.3f}{y:8.3f}{z:8.3f}"
                "  1.00 20.00          {element:>2s}\n".format(
                    serial=i+1,
                    atom_type="CA",
                    res_type=residue_type,
                    residue_num=i+1,
                    x=coords[0],
                    y=coords[1],
                    z=coords[2],
                    element='C'
                )
            )
        
        f.write("ENDMDL\n")
        f.write("END\n")


def create_test_ligand_sdf(ligand_coords, ligand_one_hot, ligand_edge_index, ligand_edge_attr, output_file):
    """Create a test SDF file from ligand coordinates and connectivity"""
    from src import const
    
    idx2atom = const.IDX2ATOM
    idx2bond = const.IDX2BOND
    
    # Create RDKit molecule
    mol = Chem.RWMol()
    
    # Add atoms
    for one_hot in ligand_one_hot:
        atom_idx = np.argmax(one_hot)
        atom_type = idx2atom.get(atom_idx, 'C')
        mol.AddAtom(Chem.Atom(atom_type))
    
    # Add bonds
    if ligand_edge_index.shape[1] > 0:
        # Process edges to avoid duplicates
        added_bonds = set()
        for i in range(ligand_edge_index.shape[1]):
            atom1 = int(ligand_edge_index[0, i])
            atom2 = int(ligand_edge_index[1, i])
            
            # Skip self-loops and already added bonds
            if atom1 == atom2 or (min(atom1, atom2), max(atom1, atom2)) in added_bonds:
                continue
            
            # Get bond type from edge attributes
            bond_idx = np.argmax(ligand_edge_attr[i])
            bond_type = idx2bond.get(bond_idx, Chem.rdchem.BondType.SINGLE)
            
            try:
                mol.AddBond(atom1, atom2, bond_type)
                added_bonds.add((min(atom1, atom2), max(atom1, atom2)))
            except:
                # Skip invalid bonds
                pass
    
    # Add conformer with coordinates
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, coords in enumerate(ligand_coords):
        conf.SetAtomPosition(i, (float(coords[0]), float(coords[1]), float(coords[2])))
    mol.AddConformer(conf)
    
    # Write to SDF file
    Chem.MolToMolFile(mol, output_file)
    return mol


def create_simple_test_pocket(n_residues=20):
    """Create a simple test pocket for basic functionality testing"""
    from src import const
    
    # Create random coordinates in a reasonable range
    coords = np.random.randn(n_residues, 3).astype(np.float32) * 10.0
    
    # Create one-hot encoding (random residue types)
    one_hot = np.zeros((n_residues, const.N_RESIDUE_TYPES), dtype=np.float32)
    for i in range(n_residues):
        residue_idx = np.random.randint(0, min(20, const.N_RESIDUE_TYPES))  # Use common amino acids
        one_hot[i, residue_idx] = 1.0
    
    # Create simple edge connectivity (chain-like)
    edge_index = []
    edge_attr = []
    for i in range(n_residues - 1):
        # Add backbone connections
        edge_index.extend([[i, i+1], [i+1, i]])
        distance = np.linalg.norm(coords[i] - coords[i+1])
        edge_attr.extend([[distance, 1], [distance, 1]])  # [distance, is_backbone]
    
    edge_index = np.array(edge_index).T if edge_index else np.zeros((2, 0), dtype=np.int64)
    edge_attr = np.array(edge_attr) if edge_attr else np.zeros((0, 2), dtype=np.float32)
    
    return coords, one_hot, edge_index, edge_attr


def create_simple_test_ligand(n_atoms=15):
    """Create a simple test ligand for basic functionality testing"""
    from src import const
    
    # Create random coordinates
    coords = np.random.randn(n_atoms, 3).astype(np.float32) * 3.0
    
    # Create one-hot encoding (mostly carbon with some other atoms)
    one_hot = np.zeros((n_atoms, const.N_ATOM_TYPES), dtype=np.float32)
    for i in range(n_atoms):
        if i < n_atoms * 0.7:  # 70% carbon
            atom_idx = const.ATOM2IDX['C']
        elif i < n_atoms * 0.9:  # 20% nitrogen/oxygen
            atom_idx = const.ATOM2IDX[np.random.choice(['N', 'O'])]
        else:  # 10% other
            atom_idx = const.ATOM2IDX[np.random.choice(['S', 'P', 'F'])]
        one_hot[i, atom_idx] = 1.0
    
    # Create simple connectivity (linear chain with some branches)
    edge_index = []
    edge_attr = []
    
    # Linear chain
    for i in range(n_atoms - 1):
        edge_index.extend([[i, i+1], [i+1, i]])
        bond_features = np.zeros(const.N_BOND_TYPES)
        bond_features[const.BOND2IDX[Chem.rdchem.BondType.SINGLE]] = 1.0
        edge_attr.extend([bond_features, bond_features])
    
    edge_index = np.array(edge_index).T if edge_index else np.zeros((2, 0), dtype=np.int64)
    edge_attr = np.array(edge_attr) if edge_attr else np.zeros((0, const.N_BOND_TYPES), dtype=np.float32)
    
    return coords, one_hot, edge_index, edge_attr
