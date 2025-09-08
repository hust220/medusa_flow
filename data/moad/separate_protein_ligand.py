import sys
import os
import argparse
import numpy as np
from rdkit import Chem
from rdkit import RDLogger
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

# Add the path to import pdb_utils from main src
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
from pdb_utils import Structure, Chain, Model

# Non-ligand molecules to exclude (water, ions, crystallization agents, etc.)
EXCLUDED_FROM_LIGANDS = {
    'HOH', 'WAT', 'TIP', 'TIP3', 'H2O', 'DOD', 'D2O', 'SOL',  # Water
    'NA', 'CL', 'K', 'MG', 'CA', 'ZN', 'FE', 'MN', 'CU', 'NI', 'CO',  # Common ions
    'BR', 'I', 'F', 'LI', 'RB', 'CS', 'SR', 'BA', 'CD', 'HG', 'PB',  # More ions
    'SO4', 'PO4', 'NO3', 'ACE', 'NH2', 'FOR', 'NH4',  # Small molecules/ions
    'GOL', 'EDO', 'PEG', 'MPD', 'DMS', 'BME', 'DTT', 'TCE'  # Crystallization agents
}

def build_atom_grid(atoms, box_size=3.0):
    if not atoms:
        return {}, [0, 0, 0]
    
    coords = np.array([atom.get_coord() for atom in atoms])
    range_min = coords.min(axis=0)
    
    grid = {}
    for i, atom in enumerate(atoms):
        pos = atom.get_coord()
        grid_key = tuple(((pos - range_min) / box_size).astype(int))
        
        if grid_key not in grid:
            grid[grid_key] = []
        grid[grid_key].append(i)
    
    return grid, range_min

def has_covalent_bonds_outside_residue(hetatm_residue, all_atoms, all_atoms_grid, range_min, atom_to_residue, bond_threshold=1.8, box_size=3.0, debug=False):
    # Get all atoms in the HETATM residue
    hetatm_atom_ids = {id(atom) for atom in hetatm_residue.get_atoms()}
    
    for hetatm_atom in hetatm_residue.get_atoms():
        pos = hetatm_atom.get_coord()
        grid_pos = ((pos - range_min) / box_size).astype(int)
        
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [-1, 0, 1]:
                    neighbor_key = tuple(grid_pos + [dx, dy, dz])
                    if neighbor_key in all_atoms_grid:
                        for idx in all_atoms_grid[neighbor_key]:
                            other_atom = all_atoms[idx]
                            # Skip if the other atom is in the same residue
                            if id(other_atom) in hetatm_atom_ids:
                                continue
                            
                            other_pos = other_atom.get_coord()
                            dist = np.sqrt(np.sum((pos - other_pos) ** 2))
                            if dist <= bond_threshold:
                                if debug:
                                    other_residue = atom_to_residue.get(id(other_atom))
                                    if other_residue:
                                        print(f"DEBUG: HETATM {hetatm_residue.res_name}{hetatm_residue.res_id} atom {hetatm_atom.atom_name} "
                                              f"has covalent bond (dist={dist:.2f}Å) with {other_residue.res_name}{other_residue.res_id} atom {other_atom.atom_name}")
                                    else:
                                        print(f"DEBUG: HETATM {hetatm_residue.res_name}{hetatm_residue.res_id} atom {hetatm_atom.atom_name} "
                                              f"has covalent bond (dist={dist:.2f}Å) with unknown residue atom {other_atom.atom_name}")
                                return True
    return False

def has_backbone_atoms(residue):
    backbone_atoms = {'N', 'CA', 'C', 'O'}
    residue_atoms = {atom.atom_name.strip() for atom in residue.get_atoms()}
    return len(backbone_atoms.intersection(residue_atoms)) >= 3

def find_pocket_residues(ligand_residue, all_atoms, all_atoms_grid, range_min, atom_to_residue, all_ligand_residues=None, pocket_threshold=6.0, box_size=3.0, debug=False):
    """Find all residues within pocket_threshold distance of ligand atoms"""
    pocket_residues = set()
    ligand_atom_ids = {id(atom) for atom in ligand_residue.get_atoms()}
    
    # If all_ligand_residues is provided, exclude all ligand residues
    if all_ligand_residues:
        for other_ligand in all_ligand_residues:
            if other_ligand != ligand_residue:  # Don't exclude the current ligand
                ligand_atom_ids.update({id(atom) for atom in other_ligand.get_atoms()})
    
    # Calculate grid search radius needed for pocket_threshold
    grid_radius = int(np.ceil(pocket_threshold / box_size)) + 1
    
    for ligand_atom in ligand_residue.get_atoms():
        pos = ligand_atom.get_coord()
        grid_pos = ((pos - range_min) / box_size).astype(int)
        
        # Search in a larger grid area for pocket detection
        for dx in range(-grid_radius, grid_radius + 1):
            for dy in range(-grid_radius, grid_radius + 1):
                for dz in range(-grid_radius, grid_radius + 1):
                    neighbor_key = tuple(grid_pos + [dx, dy, dz])
                    if neighbor_key in all_atoms_grid:
                        for idx in all_atoms_grid[neighbor_key]:
                            other_atom = all_atoms[idx]
                            # Skip if the other atom is in any ligand residue
                            if id(other_atom) in ligand_atom_ids:
                                continue
                            
                            other_pos = other_atom.get_coord()
                            dist = np.sqrt(np.sum((pos - other_pos) ** 2))
                            if dist <= pocket_threshold:
                                other_residue = atom_to_residue.get(id(other_atom))
                                if other_residue:
                                    # Only include protein amino acid residues (not HETATM)
                                    if not other_residue.is_hetatm() and has_backbone_atoms(other_residue):
                                        pocket_residues.add(other_residue)
                                        if debug:
                                            print(f"DEBUG: Found pocket residue {other_residue.res_name}{other_residue.res_id} "
                                                  f"(atom {other_atom.atom_name}, dist={dist:.2f}Å from ligand {ligand_residue.res_name}{ligand_residue.res_id})")
    
    return list(pocket_residues)

def is_ligand(hetatm_residue, all_atoms, all_atoms_grid, range_min, atom_to_residue, debug=False):
    # If it's in excluded list (ion/water/crystallization agent), it's not a ligand
    if hetatm_residue.res_name in EXCLUDED_FROM_LIGANDS:
        if debug:
            print(f"DEBUG: {hetatm_residue.res_name}{hetatm_residue.res_id} is excluded (ion/water/crystallization agent), not a ligand")
        return False
    # If it has no covalent bonds outside the residue, it's a ligand
    has_bonds = has_covalent_bonds_outside_residue(hetatm_residue, all_atoms, all_atoms_grid, range_min, atom_to_residue, debug=debug)
    if debug:
        if has_bonds:
            print(f"DEBUG: {hetatm_residue.res_name}{hetatm_residue.res_id} has covalent bonds outside residue, not a ligand")
        else:
            print(f"DEBUG: {hetatm_residue.res_name}{hetatm_residue.res_id} has no covalent bonds outside residue, is a ligand")
    return not has_bonds

def separate_atoms_and_residues(model):
    all_atoms = []
    all_residues = []
    atom_to_residue = {}
    
    for chain in model:
        for residue in chain:
            all_residues.append(residue)
            for atom in residue.get_atoms():
                all_atoms.append(atom)
                atom_to_residue[id(atom)] = residue
    
    return all_atoms, all_residues, atom_to_residue

def create_output_structures(model):
    protein_struct = Structure()
    ligand_struct = Structure()
    
    protein_model = type(model)(model.model_id)
    ligand_model = type(model)(model.model_id)
    
    protein_struct.models.append(protein_model)
    ligand_struct.models.append(ligand_model)
    
    return protein_struct, ligand_struct, protein_model, ligand_model

def create_pocket_structure(pocket_residues, model):
    """Create a Structure containing only the pocket residues"""
    pocket_struct = Structure()
    pocket_model = type(model)(model.model_id)
    pocket_struct.models.append(pocket_model)
    
    # Group residues by chain
    chain_residues = {}
    for residue in pocket_residues:
        chain_id = residue.chain_id
        if chain_id not in chain_residues:
            chain_residues[chain_id] = []
        chain_residues[chain_id].append(residue)
    
    # Create chains and add residues
    for chain_id, residues in chain_residues.items():
        pocket_chain = Chain(chain_id)
        pocket_model.add_chain(pocket_chain)
        for residue in residues:
            pocket_chain.add_residue(residue)
    
    return pocket_struct

def process_chains(model, all_atoms, all_atoms_grid, range_min, atom_to_residue, protein_model, ligand_model, proteins_dir=None, ligands_dir=None, pockets_dir=None, pdb_code=None, debug=False):
    protein_chains = {}
    ligand_chains = {}
    ligand_count = 0
    ligand_residue_info = []
    ligand_residues = []  # Store actual ligand residue objects
    pocket_files = []
    mol_files = []
    
    for chain in model:
        for residue in chain:
            is_residue_ligand = False
            
            if residue.is_hetatm():
                # Check if HETATM residue is a ligand
                if is_ligand(residue, all_atoms, all_atoms_grid, range_min, atom_to_residue, debug=debug):
                    is_residue_ligand = True
                    ligand_residues.append(residue)  # Store the actual residue object
                    ligand_residue_info.append({
                        'res_name': residue.res_name,
                        'res_id': residue.res_id,
                        'chain_id': chain.chain_id
                    })
                    
                    # Generate .mol file for this ligand immediately
                    mol_file = None
                    if ligands_dir and pdb_code:
                        mol_file = generate_single_ligand_mol(residue, pdb_code, ligand_count, ligands_dir)
                        if mol_file:
                            mol_files.append(mol_file)
                    
                    # Generate pocket for this ligand only if .mol file was successfully created
                    if mol_file and pockets_dir and pdb_code:
                        pocket_residues = find_pocket_residues(residue, all_atoms, all_atoms_grid, range_min, atom_to_residue, ligand_residues, debug=debug)
                        
                        if pocket_residues:
                            pocket_struct = create_pocket_structure(pocket_residues, model)
                            base_filename = f'{pdb_code}_{residue.res_name}{residue.res_id}_{chain.chain_id}_{ligand_count}'
                            pocket_path = os.path.join(pockets_dir, f'{base_filename}_pocket.pdb')
                            pocket_struct.write(pocket_path)
                            pocket_files.append(f'{base_filename}_pocket.pdb')
                            
                            if debug:
                                print(f"DEBUG: Created pocket file {base_filename}_pocket.pdb with {len(pocket_residues)} residues")
                    
                    ligand_count += 1
                    if chain.chain_id not in ligand_chains:
                        ligand_chain = type(chain)(chain.chain_id)
                        ligand_chains[chain.chain_id] = ligand_chain
                        ligand_model.add_chain(ligand_chain)
                    ligand_chains[chain.chain_id].add_residue(residue)
            
            # If not a ligand and has backbone atoms, it's protein
            if not is_residue_ligand and has_backbone_atoms(residue):
                if debug and residue.is_hetatm():
                    print(f"DEBUG: {residue.res_name}{residue.res_id} has backbone atoms, adding to protein")
                if chain.chain_id not in protein_chains:
                    protein_chain = type(chain)(chain.chain_id)
                    protein_chains[chain.chain_id] = protein_chain
                    protein_model.add_chain(protein_chain)
                protein_chains[chain.chain_id].add_residue(residue)
    
    # Write protein output file
    if proteins_dir and pdb_code:
        protein_path = os.path.join(proteins_dir, f'{pdb_code}_protein.pdb')
        protein_struct = Structure()
        protein_struct.models.append(protein_model)
        protein_struct.write(protein_path)
    
    return ligand_count, ligand_residue_info, ligand_residues, pocket_files, mol_files



def get_relevant_ligands(mol):
    if mol is None:
        return []
    
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    return [frag for frag in frags if frag is not None and 10 < frag.GetNumAtoms() <= 40]

def cleanup_temp_file(file_path):
    """Clean up temporary file if it exists"""
    if os.path.exists(file_path):
        os.remove(file_path)

def generate_single_ligand_mol(residue, pdb_code, ligand_count, ligands_dir):
    """Generate .mol file for a single ligand residue"""
    try:
        # Create a temporary PDB file with just this residue
        temp_pdb = os.path.join(ligands_dir, f'{pdb_code}_temp_single_{ligand_count}.pdb')
        
        # Create a structure with just this residue
        temp_struct = Structure()
        temp_model = Model(1)  # Use Model class directly
        temp_chain = Chain(residue.chain_id)  # Use Chain class directly
        temp_model.add_chain(temp_chain)
        temp_chain.add_residue(residue)
        temp_struct.models.append(temp_model)
        
        # Write temporary PDB
        temp_struct.write(temp_pdb)
        
        # Parse with RDKit
        mol = Chem.MolFromPDBFile(temp_pdb, sanitize=False)
        cleanup_temp_file(temp_pdb)
        
        if mol is None:
            return None
        
        # Get relevant fragments
        ligands = get_relevant_ligands(mol)
        if not ligands:
            return None
        
        # Use the first valid ligand
        lig = ligands[0]
        
        # Generate filename
        base_filename = f'{pdb_code}_{residue.res_name}{residue.res_id}_{residue.chain_id}_{ligand_count}'
        out_ligand_path = os.path.join(ligands_dir, f'{base_filename}.mol')
        
        # Save .mol file
        Chem.MolToMolFile(lig, out_ligand_path)
        
        return f'{base_filename}.mol'
        
    except Exception as e:
        return None

def process_pdb_worker(args):
    """Worker function for parallel processing"""
    fname, input_dir, proteins_dir, ligands_dir, pockets_dir, debug = args
    return process_single_pdb(fname, input_dir, proteins_dir, ligands_dir, pockets_dir, debug)

def process_single_pdb(fname, input_dir, proteins_dir, ligands_dir, pockets_dir=None, debug=False):
    pdb_code = fname.split('.')[0]
    input_path = os.path.join(input_dir, fname)

    try:
        if debug:
            print(f"DEBUG: Processing {pdb_code}")
        
        # Load structure
        struct = Structure(input_path, skip_hetatm=False, skip_water=False)
        if len(struct.models) == 0:
            if debug:
                tqdm.write(f"Warning: No models found in {pdb_code}")
            return {'ligands': 0, 'pockets': 0, 'success': False, 'error': 'No models found'}
        
        model = struct.models[0]
        
        # Prepare data structures
        all_atoms, all_residues, atom_to_residue = separate_atoms_and_residues(model)
        all_atoms_grid, range_min = build_atom_grid(all_atoms)
        
        # Create output structures
        protein_struct, ligand_struct, protein_model, ligand_model = create_output_structures(model)
        
        # Process chains and generate all output files
        ligand_count, ligand_residue_info, ligand_residues, pocket_files, mol_files = process_chains(
            model, all_atoms, all_atoms_grid, range_min, atom_to_residue, 
            protein_model, ligand_model, proteins_dir, ligands_dir, pockets_dir, pdb_code, debug=debug)
        
        if ligand_count == 0:
            if debug:
                tqdm.write(f"No ligands found in {pdb_code}")
            return {'ligands': 0, 'pockets': 0, 'success': True}
        
        if len(mol_files) > 0 and debug:
            pocket_info = f" and {len(pocket_files)} pockets" if pocket_files else ""
            tqdm.write(f"Processed {pdb_code}: found {len(mol_files)} valid ligands{pocket_info}")
        
        return {'ligands': len(mol_files), 'pockets': len(pocket_files), 'success': True}

    except Exception as e:
        tqdm.write(f"Error processing {pdb_code}: {e}")
        return {'ligands': 0, 'pockets': 0, 'success': False, 'error': str(e)}

def run(input_dir, proteins_dir, ligands_dir, pockets_dir=None, specific_file=None, debug=False, n_workers=None):
    os.makedirs(proteins_dir, exist_ok=True)
    os.makedirs(ligands_dir, exist_ok=True)
    if pockets_dir:
        os.makedirs(pockets_dir, exist_ok=True)

    if n_workers is None:
        n_workers = min(cpu_count(), 8)  # Cap at 8 to avoid excessive memory usage

    if specific_file:
        # Process only the specific file
        if specific_file.endswith('.bio1') and os.path.exists(os.path.join(input_dir, specific_file)):
            print(f"Processing specific file: {specific_file}")
            result = process_single_pdb(specific_file, input_dir, proteins_dir, ligands_dir, pockets_dir, debug=debug)
            if result and result['success']:
                print(f"Successfully processed {specific_file}: {result['ligands']} ligands, {result['pockets']} pockets")
            else:
                print(f"Failed to process {specific_file}")
        else:
            print(f"File {specific_file} not found or not a .bio1 file")
    else:
        # Process all files in parallel
        bio1_files = [f for f in os.listdir(input_dir) if f.endswith('.bio1')]
        
        if not bio1_files:
            print("No .bio1 files found in input directory")
            return
            
        print(f"Processing {len(bio1_files)} files using {n_workers} workers...")
        
        # Prepare arguments for parallel processing
        worker_args = [(fname, input_dir, proteins_dir, ligands_dir, pockets_dir, debug) 
                       for fname in bio1_files]
        
        with Pool(n_workers) as pool:
            results = list(tqdm(pool.imap(process_pdb_worker, worker_args), total=len(bio1_files)))
        
        # Display summary statistics
        total_files = len(bio1_files)
        successful_files = sum(1 for r in results if r and r['success'])
        failed_files = total_files - successful_files
        total_ligands = sum(r['ligands'] for r in results if r and r['success'])
        total_pockets = sum(r['pockets'] for r in results if r and r['success'])
        
        print(f"\n=== Processing Summary ===")
        print(f"Total files processed: {total_files}")
        print(f"Successful: {successful_files}")
        print(f"Failed: {failed_files}")
        print(f"Total ligands found: {total_ligands}")
        if pockets_dir:
            print(f"Total pockets generated: {total_pockets}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('in_dir', type=str, help='Input directory containing .bio1 files')
    parser.add_argument('proteins_dir', type=str, help='Output directory for protein files')
    parser.add_argument('ligands_dir', type=str, help='Output directory for ligand files')
    parser.add_argument('--pockets_dir', type=str, help='Output directory for pocket files (optional)')
    parser.add_argument('--file', type=str, help='Process only this specific .bio1 file (e.g., 3o3e.bio1)')
    parser.add_argument('--workers', type=int, default=None, 
                        help=f'Number of parallel workers (default: min(CPU count, 8) = {min(cpu_count(), 8)})')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode to print covalent bond information')
    args = parser.parse_args()

    RDLogger.DisableLog('rdApp.*')
    run(args.in_dir, args.proteins_dir, args.ligands_dir, args.pockets_dir, args.file, args.debug, args.workers)
