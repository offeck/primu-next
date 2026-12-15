/*
 * Research extension to the PRIMU/Inria Gaussian rasterizer.
 * The bundled upstream source remains under its original LICENSE.md.
 * This entry reads the unchanged native forward tile buffers.
 */
#include <cstdint>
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

__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
fullFootprintKernel(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    const int W, const int H,
    const float2* __restrict__ points_xy,
    const float4* __restrict__ conic_opacity,
    float* __restrict__ totals,
    float* __restrict__ final_transmittance)
{
    auto block = cg::this_thread_block();
    const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    const uint2 pix_min = {
        block.group_index().x * BLOCK_X,
        block.group_index().y * BLOCK_Y
    };
    const uint2 pix = {
        pix_min.x + block.thread_index().x,
        pix_min.y + block.thread_index().y
    };
    const bool inside = pix.x < W && pix.y < H;
    const float2 pixf = {float(pix.x), float(pix.y)};
    const uint2 range = ranges[
        block.group_index().y * horizontal_blocks + block.group_index().x
    ];
    const int rounds = (range.y - range.x + kTileThreads - 1) / kTileThreads;
    int remaining = range.y - range.x;
    __shared__ int ids[kTileThreads];
    __shared__ float2 xy[kTileThreads];
    __shared__ float4 conics[kTileThreads];
    float T = 1.0f;

    // Every native tile-list entry is visited. In particular, neither a
    // low-transmittance thread nor an entirely opaque tile terminates early.
    for (int round = 0; round < rounds; ++round, remaining -= kTileThreads) {
        block.sync();
        const int offset = round * kTileThreads + block.thread_rank();
        if (range.x + offset < range.y) {
            const int id = point_list[range.x + offset];
            ids[block.thread_rank()] = id;
            xy[block.thread_rank()] = points_xy[id];
            conics[block.thread_rank()] = conic_opacity[id];
        }
        block.sync();
        for (int j = 0; inside && j < min(kTileThreads, remaining); ++j) {
            const float2 delta = {xy[j].x - pixf.x, xy[j].y - pixf.y};
            const float4 conic = conics[j];
            const float power = -0.5f * (
                conic.x * delta.x * delta.x + conic.z * delta.y * delta.y
            ) - conic.y * delta.x * delta.y;
            if (power > 0.0f)
                continue;
            const float alpha = min(0.99f, conic.w * exp(power));
            if (alpha < 1.0f / 255.0f)
                continue;
            // Native conic, alpha cap/cutoff, integer pixel centers, depth
            // order, image crop and tile culling are preserved. The Gaussian
            // that crosses T_after < 1e-4 is included, as are all later ones.
            atomicAdd(&totals[2 * ids[j]], alpha);
            atomicAdd(&totals[2 * ids[j] + 1], alpha * T);
            T *= 1.0f - alpha;
        }
    }
    if (inside)
        final_transmittance[W * pix.y + pix.x] = T;
}

void checkBuffers(
    const int64_t P, const int64_t R, const int64_t W, const int64_t H,
    const torch::Tensor& geometry, const torch::Tensor& binning,
    const torch::Tensor& image)
{
    TORCH_CHECK(P >= 0 && R >= 0 && W > 0 && H > 0, "Invalid native dimensions");
    TORCH_CHECK(P < std::numeric_limits<int>::max() / 2 &&
                R < std::numeric_limits<int>::max() &&
                W * H < std::numeric_limits<int>::max(),
                "Native index bound exceeded");
    for (const auto& t : {geometry, binning, image}) {
        TORCH_CHECK(t.is_cuda() && t.is_contiguous() &&
                    t.scalar_type() == torch::kUInt8,
                    "Expected contiguous CUDA byte buffers");
        TORCH_CHECK(t.device() == geometry.device(), "Mixed buffer devices");
    }
    if (P == 0 || R == 0)
        return;
    TORCH_CHECK(
        geometry.numel() >= int64_t(CudaRasterizer::required<CudaRasterizer::GeometryState>(P)) &&
        binning.numel() >= int64_t(CudaRasterizer::required<CudaRasterizer::BinningState>(R)) &&
        image.numel() >= int64_t(CudaRasterizer::required<CudaRasterizer::ImageState>(W * H)),
        "Native buffer length/layout mismatch"
    );
}

std::vector<torch::Tensor> fullFootprint(
    const int64_t P, const int64_t R, const int64_t W, const int64_t H,
    const torch::Tensor& geometry, const torch::Tensor& binning,
    const torch::Tensor& image)
{
    checkBuffers(P, R, W, H, geometry, binning, image);
    const c10::cuda::CUDAGuard guard(geometry.device());
    auto options = geometry.options().dtype(torch::kFloat32);
    auto totals = torch::zeros({P, 2}, options);
    auto trans = torch::ones({H, W}, options);
    if (P == 0 || R == 0)
        return {totals, trans};
    char* gp = reinterpret_cast<char*>(geometry.data_ptr());
    char* bp = reinterpret_cast<char*>(binning.data_ptr());
    char* ip = reinterpret_cast<char*>(image.data_ptr());
    auto g = CudaRasterizer::GeometryState::fromChunk(gp, P);
    auto b = CudaRasterizer::BinningState::fromChunk(bp, R);
    auto im = CudaRasterizer::ImageState::fromChunk(ip, W * H);
    const dim3 grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, 1);
    const dim3 block(BLOCK_X, BLOCK_Y, 1);
    fullFootprintKernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        im.ranges, b.point_list, W, H, g.means2D, g.conic_opacity,
        totals.data_ptr<float>(), trans.data_ptr<float>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {totals, trans};
}

// Tiny-fixture inspection only, never a scene-scale contributor export.
std::vector<torch::Tensor> fixtureBuffers(
    const int64_t P, const int64_t R, const int64_t W, const int64_t H,
    const torch::Tensor& geometry, const torch::Tensor& binning,
    const torch::Tensor& image)
{
    TORCH_CHECK(P > 0 && P <= 16 && R > 0 && R <= 2000 &&
                W * H <= 4096, "Fixture inspection bound exceeded");
    checkBuffers(P, R, W, H, geometry, binning, image);
    const c10::cuda::CUDAGuard guard(geometry.device());
    char* gp = reinterpret_cast<char*>(geometry.data_ptr());
    char* bp = reinterpret_cast<char*>(binning.data_ptr());
    char* ip = reinterpret_cast<char*>(image.data_ptr());
    auto g = CudaRasterizer::GeometryState::fromChunk(gp, P);
    auto b = CudaRasterizer::BinningState::fromChunk(bp, R);
    auto im = CudaRasterizer::ImageState::fromChunk(ip, W * H);
    const int64_t tiles = ((W + BLOCK_X - 1) / BLOCK_X) * ((H + BLOCK_Y - 1) / BLOCK_Y);
    auto floats = geometry.options().dtype(torch::kFloat32);
    auto ints = geometry.options().dtype(torch::kInt32);
    return {
        torch::from_blob(g.means2D, {P, 2}, floats).clone(),
        torch::from_blob(g.conic_opacity, {P, 4}, floats).clone(),
        torch::from_blob(g.depths, {P}, floats).clone(),
        torch::from_blob(im.ranges, {tiles, 2}, ints).clone(),
        torch::from_blob(b.point_list, {R}, ints).clone()
    };
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // These are the untouched upstream functions, linked into this distinct module.
    m.def("rasterize_gaussians", &RasterizeGaussiansCUDA);
    m.def("backproject_to_gaussians", &BackprojectToGaussiansCUDA);
    m.def("full_footprint", &fullFootprint);
    m.def("fixture_buffers", &fixtureBuffers);
    m.attr("block_x") = BLOCK_X;
    m.attr("block_y") = BLOCK_Y;
}
