// What the kernels' `#include <cuda_fp16.h>` finds in a HIP build (build.rs puts this
// directory first in the include path): the names of CUDA that HIP lacks.
#pragma once
#include "compat.cuh"
