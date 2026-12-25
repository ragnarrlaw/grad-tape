# check_hosea.py  -> python check_hosea.py model.safetensors
import sys
from safetensors.numpy import load_file

for name, array in load_file(sys.argv[1]).items():
    print(name, array.dtype, array.shape, array.ravel()[:5])
