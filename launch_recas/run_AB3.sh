#!/bin/bash

# attivo env
source /lustrehome/verobutt/spatial-trans/.venv/bin/activate

# Disabilita il file locking HDF5 su Lustre
export HDF5_USE_FILE_LOCKING=FALSE
# lancio il main

python -u /lustrehome/verobutt/spatial-trans/spatial-trans/main_AB3.py "$@"