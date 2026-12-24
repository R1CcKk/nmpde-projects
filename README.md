```bash
source /u/sw/etc/bash.bashrc
module load gcc-glibc dealii
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
mpirun -np 2 ./build/project-07 parameters/default.prm
```
