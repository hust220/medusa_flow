import torch
import numpy as np
from typing import List, Tuple, Dict, Optional
from src.pdb_utils import Atom, Residue
from src.const import generate_mappings

# UNRES coarse-grained model atom types
# Each residue is represented by 2 beads: backbone and sidechain
# Each amino acid has unique backbone and sidechain types
ALLOWED_UNRES_TYPES = [
    # ALA (Alanine)
    'ALA_BB', 'ALA_SC',
    # ARG (Arginine)  
    'ARG_BB', 'ARG_SC',
    # ASN (Asparagine)
    'ASN_BB', 'ASN_SC',
    # ASP (Aspartic acid)
    'ASP_BB', 'ASP_SC',
    # CYS (Cysteine)
    'CYS_BB', 'CYS_SC',
    # GLN (Glutamine)
    'GLN_BB', 'GLN_SC',
    # GLU (Glutamic acid)
    'GLU_BB', 'GLU_SC',
    # GLY (Glycine) - only backbone, no sidechain
    'GLY_BB',
    # HIS (Histidine)
    'HIS_BB', 'HIS_SC',
    # ILE (Isoleucine)
    'ILE_BB', 'ILE_SC',
    # LEU (Leucine)
    'LEU_BB', 'LEU_SC',
    # LYS (Lysine)
    'LYS_BB', 'LYS_SC',
    # MET (Methionine)
    'MET_BB', 'MET_SC',
    # PHE (Phenylalanine)
    'PHE_BB', 'PHE_SC',
    # PRO (Proline)
    'PRO_BB', 'PRO_SC',
    # SER (Serine)
    'SER_BB', 'SER_SC',
    # THR (Threonine)
    'THR_BB', 'THR_SC',
    # TRP (Tryptophan)
    'TRP_BB', 'TRP_SC',
    # TYR (Tyrosine)
    'TYR_BB', 'TYR_SC',
    # VAL (Valine)
    'VAL_BB', 'VAL_SC',
    # Unknown residue type
    'UNK_BB', 'UNK_SC'
]

# Generate mappings for UNRES types
UNRES2IDX, IDX2UNRES, N_UNRES_TYPES = generate_mappings(ALLOWED_UNRES_TYPES)

def residue_name_to_unres_indices(residue_name: str) -> Tuple[int, Optional[int]]:
    """Map residue three-letter name to (backbone_idx, sidechain_idx or None).
    This derives indices from UNRES2IDX names directly, without global state."""
    name = residue_name.upper()
    bb_key = f"{name}_BB"
    sc_key = f"{name}_SC"
    bb_idx = UNRES2IDX.get(bb_key, UNRES2IDX['UNK_BB'])
    sc_idx = UNRES2IDX.get(sc_key, None) if sc_key in UNRES2IDX else None
    return bb_idx, sc_idx

def get_sidechain_atoms(residue: Residue) -> List[Atom]:
    """Get sidechain atoms (excluding backbone atoms) for a residue.
    
    Args:
        residue: Residue object
        
    Returns:
        List of sidechain atoms
    """
    # Backbone atoms that should be excluded
    backbone_atoms = {'N', 'CA', 'C', 'O', 'H', 'HA', 'H1', 'H2', 'H3'}
    
    sidechain_atoms = []
    for atom in residue.atoms:
        if atom.atom_name not in backbone_atoms:
            sidechain_atoms.append(atom)
    
    return sidechain_atoms

def get_backbone_coord(residue: Residue) -> Optional[np.ndarray]:
    """Get backbone coordinate (Cα position) for a residue.
    
    Args:
        residue: Residue object
        
    Returns:
        Cα coordinate as numpy array, or None if not found
    """
    ca_atom = residue.get_atom('CA')
    if ca_atom is not None:
        return ca_atom.get_coord()
    return None

def get_sidechain_coord(residue: Residue) -> Optional[np.ndarray]:
    """Get sidechain coordinate (center of mass of sidechain heavy atoms) for a residue.
    
    Args:
        residue: Residue object
        
    Returns:
        Sidechain center of mass coordinate as numpy array, or None if no sidechain
    """
    sidechain_atoms = get_sidechain_atoms(residue)
    
    if not sidechain_atoms:
        return None
    
    # Calculate center of mass of sidechain heavy atoms
    coords = np.array([atom.get_coord() for atom in sidechain_atoms])
    return np.mean(coords, axis=0)

def residue_to_unres_beads(residue: Residue) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[int], Optional[int]]:
    """Convert a residue to UNRES backbone and sidechain beads.
    Returns (backbone_coord, sidechain_coord, backbone_type_idx, sidechain_type_idx).
    Sidechain fields are None if residue has no sidechain (e.g., GLY)."""
    bb_idx, sc_idx = residue_name_to_unres_indices(residue.res_name)
    bb_coord = get_backbone_coord(residue)
    sc_coord = None
    if sc_idx is not None:
        sc_coord = get_sidechain_coord(residue)
    return bb_coord, sc_coord, bb_idx, sc_idx

__all__ = [
    'ALLOWED_UNRES_TYPES', 'UNRES2IDX', 'IDX2UNRES', 'N_UNRES_TYPES',
    'get_backbone_coord', 'get_sidechain_coord', 'residue_to_unres_beads',
    'residue_name_to_unres_indices'
]
