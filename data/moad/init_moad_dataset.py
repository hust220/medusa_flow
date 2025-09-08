import os
import sys
import numpy as np
import pickle
from rdkit import Chem
from io import StringIO

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from src.db_utils import db_connection
from src.pdb_utils import Structure
from src import const
# Import functions from datasets.py to avoid code duplication
from src.datasets import (
    atom_one_hot, aa_one_hot, bond_one_hot,
    parse_molecule_from_rdkit, parse_pocket_from_pdb
)

def read_sdf(sdf_path):
    with Chem.SDMolSupplier(sdf_path, sanitize=False) as supplier:
        for molecule in supplier:
            yield molecule

def create_moad_dataset_table():
    try:
        with db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS moad_dataset (
                    id SERIAL PRIMARY KEY,
                    name TEXT UNIQUE,
                    pocket_size INTEGER,
                    ligand_size INTEGER,
                    pocket_nedges INTEGER,
                    ligand_nedges INTEGER,
                    -- Pocket graph
                    pocket_one_hot BYTEA,
                    pocket_edge_index BYTEA,
                    pocket_edge_attr BYTEA,
                    pocket_coords BYTEA,
                    -- Ligand graph
                    ligand_one_hot BYTEA,
                    ligand_edge_index BYTEA,
                    ligand_edge_attr BYTEA,
                    ligand_coords BYTEA,
                    split TEXT
                )
                """
            )
            conn.commit()
            cursor.close()
    except Exception as e:
        print(f"Error creating moad_dataset table: {str(e)}")
        raise e

def process_and_store_moad(limit=None):
    try:
        with db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT p.name as pocket_name, p.pdb as pocket_pdb, l.mol as ligand_mol
                FROM moad_pockets p
                JOIN moad_ligands l ON p.ligand_name = l.name
                ORDER BY p.name
                """
            )
            rows = cursor.fetchall()
            cursor.close()

        if limit is not None:
            rows = rows[:limit]

        processed = 0
        with db_connection() as conn:
            cursor = conn.cursor()
            for row in rows:
                name, pocket_pdb, ligand_mol = row
                try:
                    # Parse ligand
                    mol = Chem.MolFromMolBlock(ligand_mol, sanitize=False, removeHs=True)
                    if mol is None or mol.GetNumAtoms() == 0:
                        continue
                    
                    # Remove hydrogen atoms from the molecule
                    mol = Chem.RemoveHs(mol)
                    if mol.GetNumAtoms() == 0:
                        continue
                    
                    # Parse ligand using imported functions
                    mol_pos, mol_one_hot, lig_ei, lig_ea = parse_molecule_from_rdkit(mol)

                    # Parse pocket using imported functions
                    pocket_coords, pocket_one_hot, poc_ei, poc_ea = parse_pocket_from_pdb(pocket_pdb, distance_cutoff=6.0)
                    pocket_pos = np.array(pocket_coords, dtype=np.float32)

                    # Serialize and insert separate pocket and ligand graphs
                    cursor.execute(
                        """
                        INSERT INTO moad_dataset (
                            name,
                            pocket_size, ligand_size,
                            pocket_nedges, ligand_nedges,
                            pocket_one_hot, pocket_edge_index, pocket_edge_attr, pocket_coords,
                            ligand_one_hot, ligand_edge_index, ligand_edge_attr, ligand_coords
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (name) DO NOTHING
                        """,
                        (
                            name,
                            int(pocket_pos.shape[0]),
                            int(mol.GetNumAtoms()),
                            int(poc_ei.shape[1] if poc_ei.ndim == 2 else poc_ei.shape[0]),
                            int(lig_ei.shape[1] if lig_ei.ndim == 2 else lig_ei.shape[0]),
                            pickle.dumps(pocket_one_hot),
                            pickle.dumps(poc_ei),
                            pickle.dumps(poc_ea),
                            pickle.dumps(pocket_pos),
                            pickle.dumps(mol_one_hot),
                            pickle.dumps(lig_ei),
                            pickle.dumps(lig_ea),
                            pickle.dumps(mol_pos),
                        )
                    )
                    processed += 1
                except Exception as e:
                    print(f"Error processing {name}: {str(e)}")
                    continue
            conn.commit()
            cursor.close()
        print(f"Inserted {processed} entries into moad_dataset")
    except Exception as e:
        print(f"Error processing MOAD to moad_dataset: {str(e)}")
        raise e

def set_moad_split(train_ratio=0.8, val_ratio=0.1):
    try:
        with db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM moad_dataset ORDER BY name")
            all_ids = [row[0] for row in cursor.fetchall()]
            if len(all_ids) == 0:
                print("No data found in moad_dataset table")
                return
            np.random.seed(42)
            indices = np.random.permutation(len(all_ids))
            n = len(all_ids)
            train_end = int(train_ratio * n)
            val_end = train_end + int(val_ratio * n)
            train_ids = [all_ids[i] for i in indices[:train_end]]
            val_ids = [all_ids[i] for i in indices[train_end:val_end]]
            test_ids = [all_ids[i] for i in indices[val_end:]]
            cursor.executemany("UPDATE moad_dataset SET split = 'train' WHERE name = %s", [(k,) for k in train_ids])
            cursor.executemany("UPDATE moad_dataset SET split = 'val' WHERE name = %s", [(k,) for k in val_ids])
            cursor.executemany("UPDATE moad_dataset SET split = 'test' WHERE name = %s", [(k,) for k in test_ids])
            conn.commit()
            cursor.close()
            print(f"Split assignment complete: Train={len(train_ids)}, Val={len(val_ids)}, Test={len(test_ids)}")
    except Exception as e:
        print(f"Error setting splits for MOAD: {str(e)}")
        raise e

if __name__ == "__main__":
    create_moad_dataset_table()
    process_and_store_moad()
    set_moad_split()


