Host reference sources copied unchanged from Atalla-AI/atalla-cuda at 9da65fc (Apache-2.0, same license as this repository):
`cpu_reference/reference.cpp` and `include/atalla/*.h`. `shim.cpp` re-exports the host reference under the real C ABI names so the loader and
ops can be tested for real on the CPU. This is NOT the CUDA library and says nothing about GPU behaviour.
