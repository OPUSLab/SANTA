// santa_cuda.cpp — PyTorch glue for fused S^2ANTA-prop kernels.
//
// Batched contiguous-KV update:
//   - Preserves the existing proportional-budget pass structure and math.
//   - Extends the decode path from batch size 1 to a uniform-length batched path.
//   - Supports full-cache tensors with a separate valid_len, so Python can keep
//     a fixed contiguous cache [B, L_storage, KVH, D] and advance the live prefix
//     in place during decode without prefix compaction.
//
// Supported shapes:
//   - Q layout:
//       * single: [H, D]
//       * batch : [B, H, D]
//   - K/V layout:
//       * single: [L_storage, KVH, D]
//       * batch : [B, L_storage, KVH, D]
//
// Python API:
//   decode_systematic_scalar(q_h, K_g, V_g, S, seed=42, block_n=0, want_vrows=false, valid_len=-1)
//   decode_systematic_batched(...)   # alias of the same function

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>

#include <tuple>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <cctype>

#include <cuda_runtime.h>

namespace py = pybind11;

// --- CUDA version presence ---
#if !defined(CUDA_VERSION)
#error "CUDA headers not found. Build with CUDAExtension (nvcc)."
#endif

struct ShapeInfo {
  bool batched;
  int B;
  int H;
  int D;
  int L_storage;
  int KVH;
};

// pass1 mode:
//   0 = auto (vec when eligible else WMMA-GQA)
//   1 = gqa  (force WMMA-GQA)
//   2 = vec  (force vec kernel)
static inline int _pass1_mode_from_env() {
  const char* env = std::getenv("SANTA_PASS1");
  if (!env) return 0; // auto
  std::string s(env);
  for (auto& c : s) c = (char)std::tolower((unsigned char)c);

  if (s == "gqa") return 1;
  // Back-compat alias: "perhead" used to exist; now treat it as "gqa".
  if (s == "perhead") return 1;

  if (s == "vec" || s == "gqa_vec") return 2;
  return 0; // auto
}

// Heuristic for auto block_n selection (block_n <= 0).
static inline int64_t _auto_block_n_from_L(int L) {
  if (L <= 1536) return 32;
  if (L <= 3072) return 64;
  return 256;
}

// Normalize block_n so we never divide by 0 anywhere.
// Also respects SANTA_PASS1=vec when block_n<=0 (must use 256).
static inline int64_t _normalize_block_n(int L, int64_t block_n) {
  if (block_n > 0) return block_n;

  const int mode = _pass1_mode_from_env();
  if (mode == 2) return 256;

  return _auto_block_n_from_L(L);
}

// ==== CUDA launchers (implemented in santa_cuda_kernel.cu) ====
// Pass-1 (GQA-aware grid=(T_c, KVH, B))
extern "C" void launch_pass1_tiles_wmma_gqa_bf16(const void* qraw, const void* Kraw,
                                                  int B, int H, int KVH, int L_valid, int L_storage, int D,
                                                  int block_n, int T_c, float scale,
                                                  float* m_tiles, float* ell_tiles,
                                                  void* u_stash, cudaStream_t stream);
extern "C" void launch_pass1_tiles_wmma_gqa_f16 (const void* qraw, const void* Kraw,
                                                  int B, int H, int KVH, int L_valid, int L_storage, int D,
                                                  int block_n, int T_c, float scale,
                                                  float* m_tiles, float* ell_tiles,
                                                  void* u_stash, cudaStream_t stream);

extern "C" void launch_pass1_tiles_vec_gqa_bf16(const void* qraw, const void* Kraw,
                                                 int B, int H, int KVH, int L_valid, int L_storage, int D,
                                                 int block_n, int T_c, float scale,
                                                 float* m_tiles, float* ell_tiles,
                                                 void* u_stash, cudaStream_t stream);
extern "C" void launch_pass1_tiles_vec_gqa_f16 (const void* qraw, const void* Kraw,
                                                 int B, int H, int KVH, int L_valid, int L_storage, int D,
                                                 int block_n, int T_c, float scale,
                                                 float* m_tiles, float* ell_tiles,
                                                 void* u_stash, cudaStream_t stream);

// Device tile budgets (largest remainder)
extern "C" void launch_tile_budgets(
    const float* m_tiles, const float* ell_tiles, float* m_star,
    int B, int H, int T_c, int S, uint64_t seed,
    int* S_tiles, float* invdelta_tile, float* a0_tile,
    cudaStream_t stream);

// Pass-2 (tile-local systematic; grouped; fused atomics for (b,h,d))
extern "C" void launch_pass2_grouped_fused_atomic_bf16(
    const void* Vraw, const void* Uraw,
    int B, int H, int KVH, int L_valid, int L_storage, int D,
    int block_n, int T_c,
    const float* invdelta_tile, const float* a0_tile, const int* S_tiles,
    float* out, int* rowmask, cudaStream_t stream);
extern "C" void launch_pass2_grouped_fused_atomic_f16(
    const void* Vraw, const void* Uraw,
    int B, int H, int KVH, int L_valid, int L_storage, int D,
    int block_n, int T_c,
    const float* invdelta_tile, const float* a0_tile, const int* S_tiles,
    float* out, int* rowmask, cudaStream_t stream);

// Cast+scale (fp32 -> bf16/f16) for final output
extern "C" void launch_cast_scale_out_bf16(const float* in, void* out,
                                            int B, int H, int D, float scale,
                                            cudaStream_t stream);
extern "C" void launch_cast_scale_out_f16 (const float* in, void* out,
                                            int B, int H, int D, float scale,
                                            cudaStream_t stream);

// vrows reduction (optional metric)
extern "C" void launch_reduce_vrows(const int* rowmask, int B, int KVH, int L,
                                     int* vrows, cudaStream_t stream);


static ShapeInfo _check_inputs_q_kv(const at::Tensor& q_h,
                                    const at::Tensor& K_g,
                                    const at::Tensor& V_g) {
  TORCH_CHECK(q_h.is_cuda(), "q_h must be CUDA");
  TORCH_CHECK(K_g.is_cuda() && V_g.is_cuda(), "K_g and V_g must be CUDA");

  TORCH_CHECK((q_h.scalar_type() == at::kBFloat16 || q_h.scalar_type() == at::kHalf),
              "q_h must be bf16 or f16");
  TORCH_CHECK((K_g.scalar_type() == at::kBFloat16 || K_g.scalar_type() == at::kHalf),
              "K_g must be bf16 or f16");
  TORCH_CHECK(K_g.scalar_type() == V_g.scalar_type(), "K_g and V_g must have the same dtype");
  TORCH_CHECK(q_h.scalar_type() == K_g.scalar_type(), "q_h dtype must match K_g/V_g dtype");
  TORCH_CHECK(q_h.device() == K_g.device() && q_h.device() == V_g.device(), "device mismatch");

  TORCH_CHECK(K_g.is_contiguous() && V_g.is_contiguous(),
              "K_g/V_g must be contiguous. Expected [L,KVH,D] for single or [B,L,KVH,D] for batch.");

  ShapeInfo info{};
  if (q_h.dim() == 2) {
    TORCH_CHECK(K_g.dim() == 3 && V_g.dim() == 3,
                "Single-request path expects q_h [H,D], K_g/V_g [L,KVH,D]");
    TORCH_CHECK(K_g.size(0) == V_g.size(0) && K_g.size(1) == V_g.size(1) && K_g.size(2) == V_g.size(2),
                "K_g and V_g must have the same shape");
    TORCH_CHECK(q_h.size(1) == K_g.size(2), "D mismatch (q_h.size(1) vs K_g.size(2))");

    info.batched = false;
    info.B = 1;
    info.H = (int)q_h.size(0);
    info.D = (int)q_h.size(1);
    info.L_storage = (int)K_g.size(0);
    info.KVH = (int)K_g.size(1);
    return info;
  }

  TORCH_CHECK(q_h.dim() == 3 && K_g.dim() == 4 && V_g.dim() == 4,
              "Batched path expects q_h [B,H,D], K_g/V_g [B,L,KVH,D]");
  TORCH_CHECK(K_g.size(0) == V_g.size(0) && K_g.size(1) == V_g.size(1) &&
              K_g.size(2) == V_g.size(2) && K_g.size(3) == V_g.size(3),
              "K_g and V_g must have the same shape");
  TORCH_CHECK(q_h.size(0) == K_g.size(0), "Batch mismatch between q_h and K_g/V_g");
  TORCH_CHECK(q_h.size(2) == K_g.size(3), "D mismatch (q_h.size(2) vs K_g.size(3))");

  info.batched = true;
  info.B = (int)q_h.size(0);
  info.H = (int)q_h.size(1);
  info.D = (int)q_h.size(2);
  info.L_storage = (int)K_g.size(1);
  info.KVH = (int)K_g.size(2);
  return info;
}


static std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
pass1_scores_stats(at::Tensor q_h, at::Tensor K_g,
                   const ShapeInfo& info, int L_valid,
                   int64_t block_n = 0, bool stash = true) {
  TORCH_CHECK(q_h.is_cuda() && K_g.is_cuda(), "CUDA tensors expected");
  TORCH_CHECK((q_h.scalar_type() == at::kBFloat16 || q_h.scalar_type() == at::kHalf),
              "q_h must be bf16/f16");
  TORCH_CHECK(K_g.scalar_type() == at::kBFloat16 || K_g.scalar_type() == at::kHalf,
              "K_g must be bf16/f16");
  TORCH_CHECK(q_h.scalar_type() == K_g.scalar_type(), "q_h dtype must match K_g");

  auto q = q_h.contiguous();
  TORCH_CHECK(K_g.is_contiguous(),
              "K_g must be contiguous with layout [L,KVH,D] for single or [B,L,KVH,D] for batch");

  const int B = info.B;
  const int H = info.H;
  const int D = info.D;
  const int L_storage = info.L_storage;
  const int KVH = info.KVH;

  block_n = _normalize_block_n(L_valid, block_n);
  TORCH_CHECK(block_n > 0, "internal error: normalized block_n must be > 0");
  const int bn = (int)block_n;

  TORCH_CHECK(H % KVH == 0, "H must be divisible by KVH");
  const int GH = H / KVH;
  const int T_c = (L_valid + bn - 1) / bn;

  auto optsF = q.options().dtype(at::kFloat);
  at::Tensor m_tiles;
  at::Tensor ell_tiles;
  at::Tensor m_star;
  if (info.batched) {
    m_tiles = at::empty({B, H, T_c}, optsF);
    ell_tiles = at::empty({B, H, T_c}, optsF);
    m_star = at::empty({B, H}, optsF);
  } else {
    m_tiles = at::empty({H, T_c}, optsF);
    ell_tiles = at::empty({H, T_c}, optsF);
    m_star = at::empty({H}, optsF);
  }

  auto optsKV = q.options().dtype(K_g.scalar_type());
  at::Tensor u_stash;
  if (stash) {
    if (info.batched) u_stash = at::empty({B, L_storage, H}, optsKV);
    else              u_stash = at::empty({L_storage, H}, optsKV);
  }

  const float scale = 1.0f / std::sqrt((float)D);
  auto stream = at::cuda::getCurrentCUDAStream();

  // WMMA kernel requires 16-aligned head_dim and tile width.
  const bool wmma_ok = ((D & 15) == 0) && ((bn & 15) == 0);

  // Vec path only valid for the target regime.
  const bool can_vec = (GH == 4) && (D == 128) && (bn == 256);

  const void* Kraw = (const void*)K_g.data_ptr();
  const void* Qraw = (const void*)q.data_ptr();

  const int mode = _pass1_mode_from_env();
  const bool want_vec = (mode == 2);
  if (want_vec) {
    TORCH_CHECK(can_vec,
                "SANTA_PASS1=vec requires GH=4, D=128, block_n=256. Got GH=", GH,
                " D=", D, " block_n=", bn);
  }

  const bool use_vec = (mode == 0 && can_vec) || (mode == 2);

  if (use_vec) {
    if (K_g.scalar_type() == at::kBFloat16) {
      launch_pass1_tiles_vec_gqa_bf16(Qraw, Kraw,
                                      B, H, KVH, L_valid, L_storage, D,
                                      bn, T_c, scale,
                                      m_tiles.data_ptr<float>(), ell_tiles.data_ptr<float>(),
                                      stash ? (void*)u_stash.data_ptr() : nullptr,
                                      stream.stream());
    } else {
      launch_pass1_tiles_vec_gqa_f16(Qraw, Kraw,
                                     B, H, KVH, L_valid, L_storage, D,
                                     bn, T_c, scale,
                                     m_tiles.data_ptr<float>(), ell_tiles.data_ptr<float>(),
                                     stash ? (void*)u_stash.data_ptr() : nullptr,
                                     stream.stream());
    }
  } else {
    TORCH_CHECK(wmma_ok,
                "Pass-1 WMMA-GQA requires D % 16 == 0 and block_n % 16 == 0. Got D=", D,
                " block_n=", bn);
    if (K_g.scalar_type() == at::kBFloat16) {
      launch_pass1_tiles_wmma_gqa_bf16(Qraw, Kraw,
                                       B, H, KVH, L_valid, L_storage, D,
                                       bn, T_c, scale,
                                       m_tiles.data_ptr<float>(), ell_tiles.data_ptr<float>(),
                                       stash ? (void*)u_stash.data_ptr() : nullptr,
                                       stream.stream());
    } else {
      launch_pass1_tiles_wmma_gqa_f16(Qraw, Kraw,
                                      B, H, KVH, L_valid, L_storage, D,
                                      bn, T_c, scale,
                                      m_tiles.data_ptr<float>(), ell_tiles.data_ptr<float>(),
                                      stash ? (void*)u_stash.data_ptr() : nullptr,
                                      stream.stream());
    }
  }

  AT_CUDA_CHECK(cudaGetLastError());
  // m_star is computed later inside launch_tile_budgets (fused reduce + budgets).
  return std::make_tuple(m_tiles, ell_tiles, m_star, u_stash);
}


std::tuple<at::Tensor, at::Tensor, at::Tensor>
decode_systematic_scalar(at::Tensor q_h, at::Tensor K_g, at::Tensor V_g,
                         int64_t S, uint64_t seed, int64_t block_n,
                         bool want_vrows, int64_t valid_len) {
  ShapeInfo info = _check_inputs_q_kv(q_h, K_g, V_g);

  auto stream = at::cuda::getCurrentCUDAStream();
  const int B = info.B;
  const int H = info.H;
  const int D = info.D;
  const int KVH = info.KVH;
  const int L_storage = info.L_storage;
  const int L = (valid_len > 0) ? (int)valid_len : L_storage;

  TORCH_CHECK(L > 0, "valid_len must be > 0; got ", L);
  TORCH_CHECK(L <= L_storage,
              "valid_len exceeds storage length: valid_len=", L, " storage=", L_storage);

  block_n = _normalize_block_n(L, block_n);
  TORCH_CHECK(block_n > 0,
              "block_n must be > 0, or <= 0 for auto. Got block_n=", block_n);

  const int bn = (int)block_n;
  const int T_c = (L + bn - 1) / bn;

  // Pass-1
  at::Tensor m_tiles, ell_tiles, m_star, u_stash;
  std::tie(m_tiles, ell_tiles, m_star, u_stash) =
      pass1_scores_stats(q_h, K_g, info, L, bn, /*stash=*/true);

  // Budgets per tile (largest remainder) => S_tiles, invdelta_tile = St/ell, a0 in [0,1)
  auto optsI = q_h.options().dtype(at::kInt);
  auto optsF = q_h.options().dtype(at::kFloat);
  at::Tensor S_tiles;
  at::Tensor invdelta_tile;
  at::Tensor a0_tile;
  if (info.batched) {
    S_tiles = at::empty({B, H, T_c}, optsI);
    invdelta_tile = at::empty({B, H, T_c}, optsF);
    a0_tile = at::empty({B, H, T_c}, optsF);
  } else {
    S_tiles = at::empty({H, T_c}, optsI);
    invdelta_tile = at::empty({H, T_c}, optsF);
    a0_tile = at::empty({H, T_c}, optsF);
  }

  launch_tile_budgets(m_tiles.data_ptr<float>(), ell_tiles.data_ptr<float>(), m_star.data_ptr<float>(),
                      B, H, T_c, (int)S, seed,
                      S_tiles.data_ptr<int>(), invdelta_tile.data_ptr<float>(), a0_tile.data_ptr<float>(),
                      stream.stream());
  AT_CUDA_CHECK(cudaGetLastError());

  // Pass-2 accumulates into fp32 [H,D] or [B,H,D]
  at::Tensor out_fp32;
  at::Tensor rowmask;
  if (info.batched) {
    out_fp32 = at::zeros({B, H, D}, optsF);
    if (want_vrows) rowmask = at::zeros({B, KVH, L}, optsI);
  } else {
    out_fp32 = at::zeros({H, D}, optsF);
    if (want_vrows) rowmask = at::zeros({1, KVH, L}, optsI);
  }

  const void* Vraw = (const void*)V_g.data_ptr();
  const void* Uraw = (const void*)u_stash.data_ptr();

  if (V_g.scalar_type() == at::kBFloat16) {
    launch_pass2_grouped_fused_atomic_bf16(
        Vraw, Uraw,
        B, H, KVH, L, L_storage, D,
        bn, T_c,
        invdelta_tile.data_ptr<float>(), a0_tile.data_ptr<float>(), S_tiles.data_ptr<int>(),
        out_fp32.data_ptr<float>(), want_vrows ? rowmask.data_ptr<int>() : nullptr, stream.stream());
  } else {
    launch_pass2_grouped_fused_atomic_f16(
        Vraw, Uraw,
        B, H, KVH, L, L_storage, D,
        bn, T_c,
        invdelta_tile.data_ptr<float>(), a0_tile.data_ptr<float>(), S_tiles.data_ptr<int>(),
        out_fp32.data_ptr<float>(), want_vrows ? rowmask.data_ptr<int>() : nullptr, stream.stream());
  }
  AT_CUDA_CHECK(cudaGetLastError());

  // Cast+normalize into model dtype (bf16/f16) on GPU.
  // If S==0, output should be zeros.
  at::Tensor out;
  if (info.batched) out = at::empty({B, H, D}, q_h.options());
  else              out = at::empty({H, D}, q_h.options());

  const float scale_out = (S > 0) ? (1.0f / (float)S) : 0.0f;
  if (q_h.scalar_type() == at::kBFloat16) {
    launch_cast_scale_out_bf16(out_fp32.data_ptr<float>(), (void*)out.data_ptr(),
                               B, H, D, scale_out, stream.stream());
  } else {
    launch_cast_scale_out_f16(out_fp32.data_ptr<float>(), (void*)out.data_ptr(),
                              B, H, D, scale_out, stream.stream());
  }
  AT_CUDA_CHECK(cudaGetLastError());

  at::Tensor vrows = at::empty({0}, optsI);
  if (want_vrows) {
    if (info.batched) {
      vrows = at::empty({B, KVH}, optsI);
      launch_reduce_vrows(rowmask.data_ptr<int>(), B, KVH, L, vrows.data_ptr<int>(), stream.stream());
    } else {
      at::Tensor vrows_b = at::empty({1, KVH}, optsI);
      launch_reduce_vrows(rowmask.data_ptr<int>(), 1, KVH, L, vrows_b.data_ptr<int>(), stream.stream());
      vrows = vrows_b.squeeze(0);
    }
    AT_CUDA_CHECK(cudaGetLastError());
  }

  return std::make_tuple(out, m_star, vrows);
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  // block_n default is 0 => auto heuristic
  m.def("decode_systematic_scalar", &decode_systematic_scalar,
        py::arg("q_h"), py::arg("K_g"), py::arg("V_g"), py::arg("S"),
        py::arg("seed") = 42ULL,
        py::arg("block_n") = 0,
        py::arg("want_vrows") = false,
        py::arg("valid_len") = -1);

  m.def("decode_systematic_batched", &decode_systematic_scalar,
        py::arg("q_h"), py::arg("K_g"), py::arg("V_g"), py::arg("S"),
        py::arg("seed") = 42ULL,
        py::arg("block_n") = 0,
        py::arg("want_vrows") = false,
        py::arg("valid_len") = -1);
}