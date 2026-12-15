// GPU inference only for numeric, single-output, finite 13-column HGB rows.
// The fitted tree values already include the learning rate.
#include <cuda_runtime.h>

__global__ void walk(const float* x, const int* offsets, const int* nodes,
                     const double* data, double* output, int n, int ntrees, double intercept) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    double acc = intercept;
    for (int t = 0; t < ntrees; ++t) {
        int i = offsets[t];
        while (nodes[i*3] >= 0) {
            const double feature = static_cast<double>(x[row*13 + nodes[i*3]]);
            i = nodes[i*3 + (feature <= data[i*2] ? 1 : 2)];
        }
        acc += data[i*2+1];
    }
    output[row] = acc;
}

extern "C" int predict_hgb(const float* x, const int* offsets, const int* nodes,
                          const double* data, double* output, int n, int nt, double intercept,
                          cudaStream_t stream) {
    walk<<<(n+255)/256,256,0,stream>>>(x,offsets,nodes,data,output,n,nt,intercept);
    return static_cast<int>(cudaGetLastError());
}
