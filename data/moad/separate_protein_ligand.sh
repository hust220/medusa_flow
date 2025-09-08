script_path=/home/tyq4zn/medusa_flow/data/moad/separate_protein_ligand.py
moad_dir=/home/tyq4zn/scratch/datasets/MOAD
workers=8
rm -rf $moad_dir/proteins
rm -rf $moad_dir/ligands
rm -rf $moad_dir/pockets
python $script_path \
 $moad_dir/BindingMOAD_2020 \
 $moad_dir/proteins \
 $moad_dir/ligands \
 --pockets_dir $moad_dir/pockets \
 --workers $workers