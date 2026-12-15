/*
 * Separate research entry over pinned PRIMU/Inria native forward buffers.
 * Upstream source remains under its original LICENSE.md and is never replaced.
 */
#include <cstdint>
#include <climits>
#include <limits>
#include <vector>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cooperative_groups.h>
#include "cuda_rasterizer/config.h"
#include "cuda_rasterizer/rasterizer_impl.h"
#include "rasterize_points.h"

namespace cg = cooperative_groups;
constexpr int kTileThreads = BLOCK_X * BLOCK_Y;
constexpr int kProbes = 4;
constexpr int kFields = 8;
constexpr int kRay = 8;

__device__ bool chol2(const float4 c, float& l11, float& l21, float& l22) {
    const float det = c.x * c.z - c.y * c.y;
    if (!(det > 0.f && c.z > 0.f)) return false;
    l11 = sqrtf(c.z / det);
    l21 = -c.y / (det * l11);
    l22 = 1.f / sqrtf(c.z); // Stable Schur complement: avoids subtracting nearly equal terms.
    return isfinite(l11) && isfinite(l21) && isfinite(l22) && l11 > 0.f && l22 > 0.f;
}

__global__ void probesKernel(int P, int W, int H, const int* radii,
    const float2* xy, const float4* conic, int* probes) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= P || radii[id] <= 0) return;
    float a, b, d;
    if (!chol2(conic[id], a, b, d)) return;
    const float dx[kProbes] = {0.f, a, -a, 0.f};
    const float dy[kProbes] = {0.f, b, -b, d};
    for (int q = 0; q < kProbes; ++q) {
        // Clipping is explicit; duplicate integer probes are invalidated.
        const int x = int(floorf(fminf(float(W - 1), fmaxf(0.f, xy[id].x + dx[q])) + .5f));
        const int y = int(floorf(fminf(float(H - 1), fmaxf(0.f, xy[id].y + dy[q])) + .5f));
        const int pix = y * W + x;
        bool duplicate = false;
        for (int old = 0; old < q; ++old)
            duplicate |= probes[id * kProbes + old] == pix;
        if (!duplicate) probes[id * kProbes + q] = pix;
    }
}

__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
sourceKernel(const uint2* ranges, const uint32_t* list, int W, int H,
    const float2* means, const float4* conics_all, const int* probes,
    const float* residual, float* raw) {
    auto block = cg::this_thread_block();
    const int x = blockIdx.x * BLOCK_X + threadIdx.x;
    const int y = blockIdx.y * BLOCK_Y + threadIdx.y;
    const bool inside = x < W && y < H;
    const int pix = y * W + x;
    const int horizontal = (W + BLOCK_X - 1) / BLOCK_X;
    const uint2 range = ranges[blockIdx.y * horizontal + blockIdx.x];
    const int rounds = (range.y - range.x + kTileThreads - 1) / kTileThreads;
    int remaining = range.y - range.x;
    __shared__ int ids[kTileThreads];
    __shared__ float2 xy[kTileThreads];
    __shared__ float4 conics[kTileThreads];
    float T = 1.f;
    // No all-threads-done or T cutoff: sampled hidden footprints keep T-before.
    for (int round = 0; round < rounds; ++round, remaining -= kTileThreads) {
        block.sync();
        const int offset = round * kTileThreads + block.thread_rank();
        if (range.x + offset < range.y) {
            const int id = list[range.x + offset];
            ids[block.thread_rank()] = id;
            xy[block.thread_rank()] = means[id];
            conics[block.thread_rank()] = conics_all[id];
        }
        block.sync();
        for (int j = 0; inside && j < min(kTileThreads, remaining); ++j) {
            const float dx = xy[j].x - x, dy = xy[j].y - y;
            const float4 c = conics[j];
            const float power = -.5f * (c.x * dx * dx + c.z * dy * dy) - c.y * dx * dy;
            if (power > 0.f) continue;
            const float alpha = min(.99f, c.w * expf(power));
            if (alpha < 1.f / 255.f) continue;
            const int id = ids[j];
            for (int q = 0; q < kProbes; ++q) {
                if (probes[id * kProbes + q] != pix) continue;
                float a, b, d;
                if (!chol2(c, a, b, d)) continue;
                const float u = -dx / a;
                const float v = (-dy - b * u) / d;
                float* row = raw + (int64_t(id) * kProbes + q) * kFields;
                row[0] = alpha;
                row[1] = T;
                row[2] = alpha * T;
                row[3] = residual[pix];
                row[4] = residual[H * W + pix];
                row[5] = residual[2 * H * W + pix];
                row[6] = u;
                row[7] = v;
            }
            T *= 1.f - alpha;
        }
    }
}

struct Contributor {
    int id, order;
    float alpha, T, mass, depth, u, v, radius, relative_order;
};

__global__ void rayKernel(const uint2* ranges, const uint32_t* list,
    int W, int H, int N, const int* pixels, const float2* xy,
    const float4* conics, const float* depths, const int* radii,
    int* result_ids, float* result, float* masses) {
    const int sample = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample >= N) return;
    const int pixel = pixels[sample], x = pixel % W, y = pixel / W;
    const int horizontal = (W + BLOCK_X - 1) / BLOCK_X;
    const uint2 range = ranges[(y / BLOCK_Y) * horizontal + x / BLOCK_X];
    Contributor kept[kRay];
    for (int i = 0; i < kRay; ++i) {
        kept[i].id = -1; kept[i].order = INT_MAX; kept[i].mass = -1.f;
    }
    float T = 1.f;
    int accepted = 0;
    for (uint32_t t = range.x; t < range.y; ++t) {
        const int id = list[t];
        const float dx = xy[id].x - x, dy = xy[id].y - y;
        const float4 c = conics[id];
        const float power = -.5f * (c.x * dx * dx + c.z * dy * dy) - c.y * dx * dy;
        if (power > 0.f) continue;
        const float alpha = min(.99f, c.w * expf(power));
        if (alpha < 1.f / 255.f) continue;
        float a, b, d;
        if (!chol2(c, a, b, d)) {
            // Every accepted owner affects T and count, even if not selected.
            // Propagate an impossible mass so the host refuses the whole record.
            masses[3 * sample] = -1.f;
            return;
        }
        ++accepted;
        const float mass = alpha * T;
        // Top contribution mass, stable native depth-order tie break.
        if (mass > kept[kRay - 1].mass) {
            {
                const float u = -dx / a;
                Contributor z = {id, int(t - range.x), alpha, T, mass, depths[id],
                    u, (-dy - b * u) / d, float(radii[id]) / max(W, H),
                    float(t - range.x) / max(1u, range.y - range.x)};
                int at = kRay - 1;
                while (at > 0 && z.mass > kept[at - 1].mass) {
                    kept[at] = kept[at - 1]; --at;
                }
                kept[at] = z;
            }
        }
        T *= 1.f - alpha;
    }
    // Preserve native depth order after selecting the eight strongest contributors.
    for (int a = 1; a < kRay; ++a) {
        Contributor z = kept[a]; int b = a;
        while (b > 0 && z.order < kept[b - 1].order) {
            kept[b] = kept[b - 1]; --b;
        }
        kept[b] = z;
    }
    float retained = 0.f;
    for (int k = 0; k < kRay; ++k) {
        const Contributor z = kept[k];
        if (z.id < 0) continue;
        result_ids[sample * kRay + k] = z.id;
        float* row = result + (int64_t(sample) * kRay + k) * kFields;
        row[0] = z.alpha; row[1] = z.T; row[2] = z.mass; row[3] = z.depth;
        row[4] = z.u; row[5] = z.v; row[6] = z.radius; row[7] = z.relative_order;
        retained += z.mass;
    }
    masses[3 * sample] = 1.f - T;
    masses[3 * sample + 1] = retained;
    masses[3 * sample + 2] = float(accepted);
}

void checkBuffers(int64_t P, int64_t R, int64_t W, int64_t H,
    const torch::Tensor& geometry, const torch::Tensor& binning,
    const torch::Tensor& image, const torch::Tensor& radii) {
    TORCH_CHECK(P >= 0 && R >= 0 && W > 0 && H > 0, "Invalid dimensions");
    TORCH_CHECK(P < std::numeric_limits<int>::max() / 32 &&
        R < std::numeric_limits<int>::max() && W * H < std::numeric_limits<int>::max(),
        "Native index bound exceeded");
    for (const auto& t : {geometry, binning, image}) {
        TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == torch::kUInt8
            && t.device() == geometry.device(), "Invalid native byte buffer");
    }
    TORCH_CHECK(radii.is_cuda() && radii.is_contiguous() && radii.scalar_type() == torch::kInt32
        && radii.device() == geometry.device() && radii.numel() == P, "Invalid native radii");
    if (P == 0 || R == 0) return;
    TORCH_CHECK(geometry.numel() >= int64_t(CudaRasterizer::required<CudaRasterizer::GeometryState>(P))
        && binning.numel() >= int64_t(CudaRasterizer::required<CudaRasterizer::BinningState>(R))
        && image.numel() >= int64_t(CudaRasterizer::required<CudaRasterizer::ImageState>(W * H)),
        "Native layout length mismatch");
}

std::vector<torch::Tensor> sourceSamples(int64_t P, int64_t R, int64_t W, int64_t H,
    const torch::Tensor& geometry, const torch::Tensor& binning, const torch::Tensor& image,
    const torch::Tensor& radii, const torch::Tensor& residual) {
    checkBuffers(P, R, W, H, geometry, binning, image, radii);
    TORCH_CHECK(residual.is_cuda() && residual.is_contiguous()
        && residual.scalar_type() == torch::kFloat32 && residual.device() == geometry.device()
        && residual.dim() == 3 && residual.size(0) == 3 && residual.size(1) == H
        && residual.size(2) == W, "Expected contiguous source residual [3,H,W]");
    const c10::cuda::CUDAGuard guard(geometry.device());
    auto raw = torch::zeros({P, kProbes, kFields}, geometry.options().dtype(torch::kFloat32));
    auto probes = torch::full({P, kProbes}, -1, geometry.options().dtype(torch::kInt32));
    if (P == 0 || R == 0) return {raw, probes};
    char* gp = reinterpret_cast<char*>(geometry.data_ptr());
    char* bp = reinterpret_cast<char*>(binning.data_ptr());
    char* ip = reinterpret_cast<char*>(image.data_ptr());
    auto g = CudaRasterizer::GeometryState::fromChunk(gp, P);
    auto b = CudaRasterizer::BinningState::fromChunk(bp, R);
    auto im = CudaRasterizer::ImageState::fromChunk(ip, W * H);
    auto stream = at::cuda::getCurrentCUDAStream();
    probesKernel<<<(P + 255) / 256, 256, 0, stream>>>(P, W, H, radii.data_ptr<int>(),
        g.means2D, g.conic_opacity, probes.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    sourceKernel<<<dim3((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y),
        dim3(BLOCK_X, BLOCK_Y), 0, stream>>>(im.ranges, b.point_list, W, H,
        g.means2D, g.conic_opacity, probes.data_ptr<int>(), residual.data_ptr<float>(),
        raw.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {raw, probes};
}

std::vector<torch::Tensor> raySamples(int64_t P, int64_t R, int64_t W, int64_t H,
    const torch::Tensor& geometry, const torch::Tensor& binning, const torch::Tensor& image,
    const torch::Tensor& radii, const torch::Tensor& pixels) {
    checkBuffers(P, R, W, H, geometry, binning, image, radii);
    TORCH_CHECK(pixels.is_cuda() && pixels.is_contiguous() && pixels.scalar_type() == torch::kInt32
        && pixels.device() == geometry.device() && pixels.dim() == 1
        && pixels.numel() <= 65536, "Expected bounded CUDA int32 pixel cohort");
    const c10::cuda::CUDAGuard guard(geometry.device());
    const int64_t N = pixels.numel();
    if (N) TORCH_CHECK(pixels.min().item<int>() >= 0 && pixels.max().item<int>() < W * H,
        "Pixel index outside image");
    auto ids = torch::full({N, kRay}, -1, geometry.options().dtype(torch::kInt32));
    auto raw = torch::zeros({N, kRay, kFields}, geometry.options().dtype(torch::kFloat32));
    auto mass = torch::zeros({N, 3}, geometry.options().dtype(torch::kFloat32));
    if (N == 0 || P == 0 || R == 0) return {ids, raw, mass};
    char* gp = reinterpret_cast<char*>(geometry.data_ptr());
    char* bp = reinterpret_cast<char*>(binning.data_ptr());
    char* ip = reinterpret_cast<char*>(image.data_ptr());
    auto g = CudaRasterizer::GeometryState::fromChunk(gp, P);
    auto b = CudaRasterizer::BinningState::fromChunk(bp, R);
    auto im = CudaRasterizer::ImageState::fromChunk(ip, W * H);
    rayKernel<<<(N + 127) / 128, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        im.ranges, b.point_list, W, H, N, pixels.data_ptr<int>(), g.means2D,
        g.conic_opacity, g.depths, radii.data_ptr<int>(), ids.data_ptr<int>(),
        raw.data_ptr<float>(), mass.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {ids, raw, mass};
}

// Analytic qualification only; cannot inspect a full scene through this entry.
std::vector<torch::Tensor> fixtureBuffers(int64_t P, int64_t R, int64_t W, int64_t H,
    const torch::Tensor& geometry, const torch::Tensor& binning, const torch::Tensor& image,
    const torch::Tensor& radii) {
    TORCH_CHECK(P > 0 && P <= 300 && R > 0 && R <= 3000 && W * H <= 4096,
        "Fixture inspection bound exceeded");
    checkBuffers(P, R, W, H, geometry, binning, image, radii);
    const c10::cuda::CUDAGuard guard(geometry.device());
    char* gp = reinterpret_cast<char*>(geometry.data_ptr());
    char* bp = reinterpret_cast<char*>(binning.data_ptr());
    char* ip = reinterpret_cast<char*>(image.data_ptr());
    auto g = CudaRasterizer::GeometryState::fromChunk(gp, P);
    auto b = CudaRasterizer::BinningState::fromChunk(bp, R);
    auto im = CudaRasterizer::ImageState::fromChunk(ip, W * H);
    const int64_t tiles = ((W + BLOCK_X - 1) / BLOCK_X) * ((H + BLOCK_Y - 1) / BLOCK_Y);
    auto f = geometry.options().dtype(torch::kFloat32);
    auto i = geometry.options().dtype(torch::kInt32);
    return {torch::from_blob(g.means2D, {P, 2}, f).clone(),
        torch::from_blob(g.conic_opacity, {P, 4}, f).clone(),
        torch::from_blob(g.depths, {P}, f).clone(),
        torch::from_blob(im.ranges, {tiles, 2}, i).clone(),
        torch::from_blob(b.point_list, {R}, i).clone()};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rasterize_gaussians", &RasterizeGaussiansCUDA);
    m.def("backproject_to_gaussians", &BackprojectToGaussiansCUDA);
    m.def("source_samples", &sourceSamples);
    m.def("ray_samples", &raySamples);
    m.def("fixture_buffers", &fixtureBuffers);
    m.attr("block_x") = BLOCK_X; m.attr("block_y") = BLOCK_Y;
}
