// Frozen-geometry counterpart of forward.cu's alpha compositing loop.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "rasterize_points.h"
#include "cuda_rasterizer/rasterizer_impl.h"
#include "cuda_rasterizer/config.h"

using torch::Tensor;
using namespace CudaRasterizer;

std::vector<Tensor> prepare_frozen_view(
    Tensor xyz, Tensor colors, Tensor opacity, Tensor scales, Tensor rotations,
    Tensor view, Tensor proj, Tensor center, int width, int height, float tanx, float tany)
{
    const c10::cuda::CUDAGuard guard(xyz.device());
    TORCH_CHECK(xyz.dim() == 2 && xyz.size(1) == 3 && width > 0 && height > 0,
                "Invalid frozen geometry or camera dimensions");
    const int tiles = ((width + BLOCK_X - 1) / BLOCK_X) * ((height + BLOCK_Y - 1) / BLOCK_Y);
    auto ints = xyz.options().dtype(torch::kInt32);
    auto bytes = xyz.options().dtype(torch::kByte);
    auto geom_buffer = torch::empty({0}, bytes);
    auto bin_buffer = torch::empty({0}, bytes);
    auto img_buffer = torch::empty({0}, bytes);
    int rendered = 0;
    if (xyz.size(0)) {
        rendered = Rasterizer::forward(
            resizeFunctional(geom_buffer), resizeFunctional(bin_buffer), resizeFunctional(img_buffer),
            xyz.size(0), 0, 0, 0, nullptr, width, height,
            xyz.contiguous().data_ptr<float>(), nullptr, colors.contiguous().data_ptr<float>(),
            opacity.contiguous().data_ptr<float>(), scales.contiguous().data_ptr<float>(), 1.f,
            rotations.contiguous().data_ptr<float>(), nullptr, nullptr,
            view.contiguous().data_ptr<float>(), proj.contiguous().data_ptr<float>(),
            center.contiguous().data_ptr<float>(), tanx, tany, false, true,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, false, true);
    }
    if (!rendered) {
        return {torch::zeros({tiles,2},ints), torch::empty({0},ints), torch::empty({0},ints),
                torch::empty({0,2},xyz.options()), torch::empty({0,4},xyz.options())};
    }
    char* g = reinterpret_cast<char*>(geom_buffer.data_ptr());
    char* b = reinterpret_cast<char*>(bin_buffer.data_ptr());
    char* im = reinterpret_cast<char*>(img_buffer.data_ptr());
    auto geom = GeometryState::fromChunk(g, xyz.size(0));
    auto bin = BinningState::fromChunk(b, rendered);
    auto img = ImageState::fromChunk(im, tiles);
    auto ranges = torch::from_blob(img.ranges, {tiles,2}, ints).clone();
    auto point_list = torch::from_blob(bin.point_list, {rendered}, ints);
    auto radii = torch::from_blob(geom.internal_radii, {xyz.size(0)}, ints);
    auto visible = torch::nonzero(radii > 0).reshape({-1});
    auto remap = torch::empty({xyz.size(0)}, ints);
    remap.index_copy_(0, visible, torch::arange(visible.numel(), ints));
    auto xy = torch::from_blob(geom.means2D, {xyz.size(0),2}, xyz.options());
    auto conic = torch::from_blob(geom.conic_opacity, {xyz.size(0),4}, xyz.options());
    return {ranges, remap.index_select(0, point_list), visible.to(torch::kInt32),
            xy.index_select(0, visible), conic.index_select(0, visible)};
}

// One warp tests consecutive depth-sorted candidates for each sampled pixel.
// Alpha compositing visits the surviving lanes in the original order, including
// the same early-stop comparison and FP32 operations as the image renderer.
template<bool Write>
__global__ void ray_weights(
    int count, int width, int height, const int* pixels, const int2* ranges,
    const int* point_list, const int* global_ids, const float2* xy,
    const float4* conic, int* counts, const int64_t* offsets, int* ids, float* weights)
{
    constexpr int warp = 32;
    constexpr unsigned active = 0xffffffffu;
    const int lane = threadIdx.x % warp;
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    if (i >= count) return;

    const int pixel = pixels[i];
    int used = 0;
    if (pixel >= 0 && pixel < int64_t(width) * height) {
        const int x = pixel % width, y = pixel / width;
        const int tile = (y / BLOCK_Y) * ((width + BLOCK_X - 1) / BLOCK_X) + x / BLOCK_X;
        const int2 range = ranges[tile];
        float T = 1.f;
        for (int base = range.x; base < range.y; base += warp) {
            int s = 0;
            float alpha = 0.f;
            if (base + lane < range.y) {
                s = point_list[base + lane];
                const float2 p = xy[s];
                const float4 c = conic[s];
                const float dx = p.x - x, dy = p.y - y;
                const float power = -0.5f * (c.x * dx * dx + c.z * dy * dy) - c.y * dx * dy;
                if (power <= 0.f) alpha = min(0.99f, c.w * exp(power));
            }
            unsigned hits = __ballot_sync(active, alpha >= 1.f / 255.f);
            while (hits) {
                const int source = __ffs(hits) - 1;
                const float a = __shfl_sync(active, alpha, source);
                const float next = T * (1.f - a);
                if (next < 0.0001f) {
                    if (!Write && lane == 0) counts[i] = used;
                    return;
                }
                if (Write && lane == source) {
                    const int64_t pos = offsets[i] + used;
                    ids[pos] = global_ids[s];
                    weights[pos] = a * T;
                }
                ++used;
                T = next;
                hits &= hits - 1;
            }
        }
    }
    if (!Write && lane == 0) counts[i] = used;
}

std::vector<Tensor> sampled_weights(
    Tensor pixels, int width, int height, Tensor ranges, Tensor list,
    Tensor global_ids, Tensor xy, Tensor conic)
{
    TORCH_CHECK(width > 0 && height > 0 && pixels.is_cuda() && pixels.dim()==1 &&
                pixels.is_contiguous() && pixels.scalar_type()==torch::kInt32, "Invalid sampled pixels");
    const c10::cuda::CUDAGuard guard(pixels.device());
    for (const Tensor& a : {ranges, list, global_ids, xy, conic})
        TORCH_CHECK(a.device()==pixels.device() && a.is_contiguous(), "Invalid view array");
    TORCH_CHECK(ranges.scalar_type()==torch::kInt32 && list.scalar_type()==torch::kInt32 &&
                global_ids.scalar_type()==torch::kInt32 && xy.scalar_type()==torch::kFloat &&
                conic.scalar_type()==torch::kFloat && xy.numel()==2*global_ids.numel() &&
                conic.numel()==4*global_ids.numel() &&
                ranges.numel()==2*((width+BLOCK_X-1)/BLOCK_X)*((height+BLOCK_Y-1)/BLOCK_Y),
                "Invalid frozen view dimensions or types");
    auto counts = torch::zeros_like(pixels);
    auto stream = at::cuda::getCurrentCUDAStream();
    int n = pixels.numel();
    auto tile = reinterpret_cast<const int2*>(ranges.data_ptr<int>());
    auto positions = reinterpret_cast<const float2*>(xy.data_ptr<float>());
    auto params = reinterpret_cast<const float4*>(conic.data_ptr<float>());
    constexpr int threads = 128;
    constexpr int rays_per_block = threads / 32;
    const int blocks = (n + rays_per_block - 1) / rays_per_block;
    if (n) {
        ray_weights<false><<<blocks,threads,0,stream>>>(
            n,width,height,pixels.data_ptr<int>(),tile,list.data_ptr<int>(),global_ids.data_ptr<int>(),
            positions,params,counts.data_ptr<int>(),nullptr,nullptr,nullptr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    auto offsets = torch::cat({torch::zeros({1}, pixels.options().dtype(torch::kInt64)),
                               counts.cumsum(0,torch::kInt64)});
    auto size = offsets[n].item<int64_t>();
    auto ids = torch::empty({size}, pixels.options());
    auto weights = torch::empty({size}, xy.options());
    if (size) {
        ray_weights<true><<<blocks,threads,0,stream>>>(
            n,width,height,pixels.data_ptr<int>(),tile,list.data_ptr<int>(),global_ids.data_ptr<int>(),
            positions,params,nullptr,offsets.data_ptr<int64_t>(),ids.data_ptr<int>(),weights.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {ids, offsets, weights};
}
