# CUDA Matrix Addition

1024×1024 matrix addition using CUDA with 2D thread blocks.

## Build

```bash
make
```

## Run

```bash
./matrix_add
```

## Profile

```bash
make profile
```

Or with nsys:

```bash
nsys profile ./matrix_add
```

## Implementation Details

**2D Thread Blocks:**
- blockDim: 16×16 threads per block
- gridDim: ceil(1024/16)×ceil(1024/16) blocks
- Total threads: 4,194,304

**Kernel:**
- Each thread computes one element: C[row][col] = A[row][col] + B[row][col]
- Global row index: blockIdx.y * blockDim.y + threadIdx.y
- Global col index: blockIdx.x * blockDim.x + threadIdx.x
- 2D indexing provides natural mapping to matrix structure
- Better cache locality than 1D threading

**Why 2D Better Than 1D:**
- Direct row/col correspondence (no modulo/division needed)
- Self-documenting code
- Improves memory coalescing
- Adjacent threads access adjacent memory

## Output

Displays:
- Matrix dimensions
- Block and grid configuration
- Total threads launched
- Computation result and verification error
- Sample output values
