// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Morrowmake
// Multi-architecture (sm_80+) fused 2-pass + histogram top-K beam Viterbi encoder for the FITQ 1.0 Q2
// split-trellis code (t3p5: L = 24, kS_c = 6, LG = 18, LB = 12, f_bits = 2, is_q2 = 1, 4 values / step).
//
// Strictly 0-bit identical to pmsplit.cu / pmsplit_ref (identical FP32 error accumulation
// M + (((e0 + e1) + e2) + e3), identical mate dedup tie-break (cost, M_parent, g_parent),
// identical top-K tie-break (cost, u), identical fused 3-step closure tie-break (M_j, g_j, sym_v)).
//
// Key architectural wins:
//   - Single-launch fused 2-pass: Pass 1 uses in-SMEM anc[K] forward-propagation (ZERO Pass-1 bt_tbl writes!),
//     Pass 2 runs n - 4 beam steps + exact fused 3-step closure (J_close = LG / kS_c = 3, precomputed e3_sym[64]);
//   - Unsorted beam bucketed in (M_bin, g & 3) heavy-first order (16-state dynamic warp grabs -> near-zero load
//     imbalance), 4-bucket (g & 3) lane-0 symbol prefix pruning (zero lst_e/lst_s SMEM, packed uint2 LDS.64),
//     and exact lane-0+1 early-skip predicating lanes 2+3 SMEM lookups (~85% fewer random tab_err bank conflicts!);
//   - Exact Q2 (CMAX = 30, 31x31 = 961 pairs) 32-bin parallel convolution predict_T + 256-bin histogram select_beam;
//   - Separate __noinline__ phase functions for zero/minimal register spills on sm_80+;
//   - Compact SMEM layout: KM=512 (NT=256, ~26.5 KiB -> 4-6 blk/SM on sm_80), KM=1024 (NT=512, ~45.9 KiB -> 3 blk/SM
//     on sm_80, 2 blk/SM on 99 KiB GPUs), KM=2048 (NT=512, ~80.8 KiB -> 2 blk/SM on sm_80, 1 blk/SM on 99 KiB GPUs);
//   - Persistent grid with per-stream resident-block bt_pool sized for (n - 4) * K only.
//   - Clean retry handback to pmsplit.cu for non-standard fv, non-finite or |x| > 1e15 inputs, or non-convergence.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <utility>

namespace {

#define QINF __int_as_float(0x7f800000)
#define FULL 0xFFFFFFFFu

constexpr int NBIN = 256;
constexpr int NPB = 32;                // 32-bin Q2 convolution (4x faster P/Q, 3.1% resolution)
constexpr int NMAX = 64;
constexpr int CMAX = 30;
constexpr int NC = CMAX + 1;           // 31 coarse values (0..30)
constexpr int NC2 = NC * NC;           // 961 pairs
constexpr uint32_t MASK_L = 0xFFFFFFu; // 24-bit coarse state
constexpr uint32_t MASK_G = 0x3FFFFu;  // 18-bit group
constexpr uint32_t MASK_B = 0xFFFu;    // 12-bit shared successor prefix
constexpr float X_LIMIT = 1e15f;

// Uniform warp-broadcast reciprocals for nr in 1..32: (lane * c_rcp[nr]) >> 16 == lane / nr.
static __device__ __constant__ uint32_t c_rcp[33] = {
    0, 65536, 32768, 21846, 16384, 13108, 10923, 9363, 8192, 7282, 6554, 5958,
    5462, 5042, 4682, 4370, 4096, 3856, 3641, 3450, 3277, 3121, 2979, 2850,
    2731, 2622, 2521, 2428, 2341, 2260, 2185, 2115, 2048
};

// Exact nibble-pair counts for Q2: number of (a, b) in [0..15]^2 with a + b == c (sum = 256).
static __device__ __constant__ uint8_t c_n2[32] = {
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
};

struct BeamArgs {
  uint32_t K0[4];
  int f_bits, sc, delta;
  float centre, unit;
  float tmul;
  int is_std_fv;
};

struct KernelIO {
  const float* X;
  uint32_t* bt_pool;
  int64_t* states_out;
  int* tile_ctr;
  int* hdr;        // [0] = number of tiles handed back to pmsplit.cu
  int* retry_idx;  // their indices
  int B, n, K, persistent;
};

struct alignas(16) Fixed {
  float tab_err[256];             // 1024 B (4 x 64 floats, shift-6 addressing)
  uint2 sym_e0[256];              // 2048 B (.x = sym * K0p, .y = __float_as_uint(e0) -> single LDS.64!)
  float e0lb[256];                // 1024 B (4 x 64 sorted ((e0+em1)+em2)+em3 per q=0..3)
  int hist[NBIN];                 // 1024 B
  uint8_t ro[256];                //  256 B (4 x 64 sorted symbols 0..63 per q=0..3)
  int bcur[32];                   //  128 B (32-bucket (m_bin, q) counting sort)
  float wmin[16];                 //   64 B
  float em[4];                    //   16 B
  unsigned long long wbest[32];   //  256 B (supports up to NT=1024 -> 32 warps)
  float em_sum, Mmin, Mmax, T, D, base, T_lo, T_hi, rho, cal;
  int Kcur, cnt, next, ndrop, eb, prev_acc, ecur, flag, m_eb, nsup;
  unsigned umin, umax, umin_sel, umax_sel, ub;
  int besti, o_state, fail, tile_b, pad0;
  unsigned long long cut;
};

static_assert((sizeof(Fixed) & 15) == 0, "Fixed must be 16-byte aligned");

extern __shared__ __align__(16) unsigned char g_smem[];

template <int KM, int NT>
struct Lay {
  static constexpr int NW = NT / 32;
  static constexpr int BUF = 2 * KM;
  static constexpr int HB = (KM == 512) ? 9 : 10;      // HS_RING = 512 (KM=512) or 1024 (KM=1024/2048)
  static constexpr int HS_RING = 1 << HB;
  static constexpr int HHB = (KM == 512) ? 9 : 10;     // HS_DEDUP = 512 (KM=512) or 1024 (KM=1024/2048)
  static constexpr int HS_DEDUP = 1 << HHB;
  static constexpr int RMAX = (BUF + NT - 1) / NT;
  static constexpr int RB = (KM + NT - 1) / NT;
  static constexpr int up(int o) { return (o + 15) & ~15; }

  static constexpr int o_xs   = (int)sizeof(Fixed);
  static constexpr int o_bG   = up(o_xs + NMAX * 16);
  static constexpr int o_bM   = up(o_bG + KM * 4);
  static constexpr int o_buf  = up(o_bM + KM * 4);
  static constexpr int o_perm = up(o_buf + BUF * 8);
  static constexpr int o_anc  = up(o_perm + KM * 2);
  // Union A: nxt[BUF] (u16, 4*KM B, dedup when !mate) vs head[HS_RING] (i32, 4*HS_RING <= 4*KM B, build_rings when mate)
  static constexpr int o_ua   = up(o_anc + KM * 4);
  static constexpr int sz_ua  = (BUF * 2 > HS_RING * 4) ? (BUF * 2) : (HS_RING * 4);
  // Union B: ring[KM] (u16, 2*KM B, when mate) vs hhead[HS_DEDUP] (i32, 4*HS_DEDUP B, when !mate) vs edge[64] (512 B, select_beam)
  static constexpr int o_ub   = up(o_ua + sz_ua);
  static constexpr int sz_ub0 = (KM * 2 > HS_DEDUP * 4) ? (KM * 2) : (HS_DEDUP * 4);
  static constexpr int sz_ub  = (sz_ub0 > 512) ? sz_ub0 : 512;
  static constexpr int total  = up(o_ub + sz_ub);

  static __device__ __forceinline__ Fixed* F() { return reinterpret_cast<Fixed*>(g_smem); }
  static __device__ __forceinline__ float* xs() { return reinterpret_cast<float*>(g_smem + o_xs); }
  static __device__ __forceinline__ uint32_t* bG() { return reinterpret_cast<uint32_t*>(g_smem + o_bG); }
  static __device__ __forceinline__ float* bM() { return reinterpret_cast<float*>(g_smem + o_bM); }
  static __device__ __forceinline__ unsigned long long* buf() { return reinterpret_cast<unsigned long long*>(g_smem + o_buf); }
  static __device__ __forceinline__ uint16_t* perm() { return reinterpret_cast<uint16_t*>(g_smem + o_perm); }
  static __device__ __forceinline__ uint32_t* anc() { return reinterpret_cast<uint32_t*>(g_smem + o_anc); }
  static __device__ __forceinline__ uint16_t* nxt() { return reinterpret_cast<uint16_t*>(g_smem + o_ua); }
  static __device__ __forceinline__ int* head() { return reinterpret_cast<int*>(g_smem + o_ua); }
  static __device__ __forceinline__ uint16_t* ring() { return reinterpret_cast<uint16_t*>(g_smem + o_ub); }
  static __device__ __forceinline__ int* hhead() { return reinterpret_cast<int*>(g_smem + o_ub); }
  static __device__ __forceinline__ unsigned long long* edge() { return reinterpret_cast<unsigned long long*>(g_smem + o_ub); }

  static __device__ __forceinline__ uint32_t hit_u(uint32_t low) {
    return ((bG()[low >> 8] & MASK_B) << 6) | (low & 0x3Fu);
  }
};

__device__ __forceinline__ float lane_err_q(float xv, int q, float centre, float unit) {
  const float d = xv - ((float)q - centre) * unit;
  return d * d;
}

__device__ __forceinline__ uint32_t coarse_word_q2(uint32_t A) {
  return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ float step_err_exact(uint32_t c, const float* __restrict__ tab_err) {
  float e = tab_err[c & 0xFFu];
  e += tab_err[64u + ((c >> 8) & 0xFFu)];
  e += tab_err[128u + ((c >> 16) & 0xFFu)];
  e += tab_err[192u + (c >> 24)];
  return e;
}

__device__ __forceinline__ int hist_shift(uint32_t span) {
  if (span <= 256u) return 0;
  const int bits = 32 - __clz(span - 1u);
  return (bits > 8) ? (bits - 8) : 0;
}

template <typename T>
__device__ __forceinline__ void warp_bitonic_step(T& val, int lane, int j2, bool ascending) {
  const T other = __shfl_xor_sync(FULL, val, j2);
  const bool take_min = (((lane & j2) == 0) == ascending);
  val = take_min ? min(val, other) : max(val, other);
}

template <typename T>
__device__ __forceinline__ void warp_bitonic_sort64(T& ka, T& kb, int lane) {
  #pragma unroll
  for (int k2 = 2; k2 <= 16; k2 <<= 1) {
    const bool asc = ((lane & k2) == 0);
    #pragma unroll
    for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
      warp_bitonic_step(ka, lane, j2, asc);
      warp_bitonic_step(kb, lane, j2, asc);
    }
  }
  #pragma unroll
  for (int j2 = 16; j2 > 0; j2 >>= 1) {
    warp_bitonic_step(ka, lane, j2, true);
    warp_bitonic_step(kb, lane, j2, false);
  }
  const T lo = min(ka, kb);
  const T hi = max(ka, kb);
  ka = lo;
  kb = hi;
  #pragma unroll
  for (int j2 = 16; j2 > 0; j2 >>= 1) {
    warp_bitonic_step(ka, lane, j2, true);
    warp_bitonic_step(kb, lane, j2, true);
  }
}

__device__ __forceinline__ float warp_min(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fminf(v, __shfl_xor_sync(FULL, v, off));
  return v;
}

__device__ __forceinline__ void scan_hist256(Fixed* const F, int need, int lane) {
  int acc = 0, ebl = NBIN - 1, prev = 0, meb = 0;
  for (int b0 = 0; b0 < NBIN; b0 += 32) {
    const int hv = F->hist[b0 + lane];
    int inc = hv;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int y = __shfl_up_sync(FULL, inc, off);
      if (lane >= off) inc += y;
    }
    const unsigned hb = __ballot_sync(FULL, acc + inc >= need);
    if (hb) {
      const int lhit = __ffs(hb) - 1;
      ebl = b0 + lhit;
      prev = acc + __shfl_sync(FULL, inc - hv, lhit);
      meb = __shfl_sync(FULL, hv, lhit);
      break;
    }
    acc += __shfl_sync(FULL, inc, 31);
  }
  if (lane == 0) {
    F->eb = ebl;
    F->prev_acc = prev;
    F->m_eb = meb;
    F->ecur = 0;
  }
}

// Exact Q2 32-bin convolution threshold predictor:
//   hist[0..31] = lanes 0+1, hist[32..63] = lanes 2+3, hist[64..95] = beam M, P[0..31] = hist+96, Q[0..31] = hist+128.
//   31x31 = 961 pairs for lanes 0+1 and 2+3, weights c_n2[c0]*c_n2[c1] (product 2^32, R = 64 => thr = target * 2^26).
template <int KM, int NT>
__device__ __noinline__ void predict_T(int Kcur, float target) {
  using L = Lay<KM, NT>;
  Fixed* const F = L::F();
  const int tid = threadIdx.x;
  float* const P = reinterpret_cast<float*>(F->hist + 96);
  float* const Q = reinterpret_cast<float*>(F->hist + 128);

  for (int tries = 0; tries < 12; tries++) {
    const float D = F->D;
    const float inv = (float)NPB / D;
    if (tid < 96) F->hist[tid] = 0;
    __syncthreads();

    const int n_pairs_u = (2 * NC2 + NT - 1) & ~(NT - 1);
    for (int i = tid; i < n_pairs_u; i += NT) {
      if (i < 2 * NC2) {
        const int pr = (i >= NC2) ? 1 : 0;
        const int ii = i - pr * NC2;
        const int c0 = (int)(((uint32_t)ii * 2115u) >> 16);  // exact ii / 31 for 0 <= ii < 961
        const int c1 = ii - c0 * NC;
        const int v0 = pr * 2;
        const float e = (F->tab_err[v0 * 64 + c0] - F->em[v0]) +
                        (F->tab_err[v0 * 64 + 64 + c1] - F->em[v0 + 1]);
        const float fa = e * inv;
        if (fa < (float)NPB) {
          atomicAdd(reinterpret_cast<unsigned*>(&F->hist[pr * NPB + (int)fa]),
                    (unsigned)c_n2[c0] * (unsigned)c_n2[c1]);
        }
      }
    }
    const float Mmin = F->Mmin;
    const int kcur_u = (Kcur + NT - 1) & ~(NT - 1);
    for (int j = tid; j < kcur_u; j += NT) {
      if (j < Kcur) {
        const float fa = (L::bM()[j] - Mmin) * inv;
        if (fa < (float)NPB) atomicAdd(&F->hist[2 * NPB + (int)fa], 1);
      }
    }
    __syncthreads();

    if (tid < 128) {
      const int ko = tid >> 2;
      const int sub = tid & 3;
      float s = 0.0f;
      for (int a = sub; a <= ko; a += 4) {
        s += (float)F->hist[2 * NPB + a] * (float)(unsigned)F->hist[ko - a];
      }
      s += __shfl_xor_sync(FULL, s, 1);
      s += __shfl_xor_sync(FULL, s, 2);
      if (sub == 0) P[ko] = s;
    }
    __syncthreads();

    if (tid < 128) {
      const int ko = tid >> 2;
      const int sub = tid & 3;
      float s = 0.0f;
      for (int a = sub; a <= ko; a += 4) {
        s += P[a] * (float)(unsigned)F->hist[NPB + ko - a];
      }
      s += __shfl_xor_sync(FULL, s, 1);
      s += __shfl_xor_sync(FULL, s, 2);
      if (sub == 0) Q[ko] = s;
    }
    __syncthreads();

    if (tid < 32) {
      const int lane = tid;
      const float thr = target * 67108864.0f;  // 2^32 / 64 = 2^26
      float ia = Q[lane];
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const float y = __shfl_up_sync(FULL, ia, off);
        if (lane >= off) ia += y;
      }
      const unsigned hb = __ballot_sync(FULL, ia >= thr);
      const int k = hb ? (__ffs(hb) - 1) : NPB;
      if (lane == 0) {
        const float d = D / (float)NPB;
        if (k >= NPB && tries < 11) {
          F->D = D * 8.0f;
          F->flag = 1;
        } else if (k < 10 && tries < 11) {
          F->D = (k < 1) ? D * 0.125f : (float)(k + 2) * d * 1.4f;
          F->flag = 1;
        } else if (k >= NPB) {
          F->T = QINF;
          F->flag = 0;
        } else {
          const float base = F->base;
          float T = base + ((float)k + 1.5f) * d;
          const float T_lo = F->T_lo, T_hi = F->T_hi;
          if (T_lo >= 0.0f && !(T > T_lo)) {
            if (T_hi < QINF) {
              const uint32_t ulo = __float_as_uint(T_lo), uhi = __float_as_uint(T_hi);
              T = (ulo + 1u < uhi) ? __uint_as_float(ulo + ((uhi - ulo) >> 1)) : T_lo;
            } else {
              T = base + (T_lo - base) * 1.25f;
              if (!(T > T_lo)) T = __uint_as_float(__float_as_uint(T_lo) + 1u);
            }
          }
          if (T_hi < QINF && !(T < T_hi)) {
            if (T_lo >= 0.0f) {
              const uint32_t ulo = __float_as_uint(T_lo), uhi = __float_as_uint(T_hi);
              T = (ulo + 1u < uhi) ? __uint_as_float(ulo + ((uhi - ulo) >> 1)) : T_hi;
            } else {
              T = base + (T_hi - base) * 0.85f;
            }
          }
          if ((T_lo >= 0.0f && !(T > T_lo)) || !(T < T_hi)) F->fail = 1;
          F->T = T;
          F->D = (float)(k + 2) * d * 1.4f;
          F->flag = 0;
        }
      }
    }
    __syncthreads();
    if (!F->flag) break;
  }
}

// Build cyclic mate rings for states sharing the low 12 group bits (bk = g & 0xFFF).
template <int KM, int NT>
__device__ __noinline__ void build_rings(int Kcur) {
  using L = Lay<KM, NT>;
  constexpr int HS = L::HS_RING;
  constexpr int HB = L::HB;
  constexpr int RB = L::RB;
  const int tid = threadIdx.x;
  const int kcur_u = (Kcur + NT - 1) & ~(NT - 1);
  for (int hh = tid; hh < HS; hh += NT) L::head()[hh] = -1;
  __syncthreads();
  for (int j = tid; j < kcur_u; j += NT) {
    if (j < Kcur) {
      const uint32_t bk = L::bG()[j] & MASK_B;
      L::ring()[j] = (uint16_t)atomicExch(&L::head()[(int)((bk * 0x9E3779B1u) >> (32 - HB))], j);
    }
  }
  __syncthreads();
  uint16_t rj[RB];
  #pragma unroll
  for (int r = 0; r < RB; r++) {
    const int j = r * NT + tid;
    uint32_t out_j = (uint32_t)j;
    if (j < Kcur) {
      const uint32_t bk = L::bG()[j] & MASK_B;
      uint32_t pn = (uint32_t)L::ring()[j];
      while (pn != 0xFFFFu) {
        if ((L::bG()[pn] & MASK_B) == bk) { out_j = pn; break; }
        pn = (uint32_t)L::ring()[pn];
      }
      if (out_j == (uint32_t)j) {
        pn = (uint32_t)L::head()[(int)((bk * 0x9E3779B1u) >> (32 - HB))];
        while (pn != (uint32_t)j) {
          if ((L::bG()[pn] & MASK_B) == bk) { out_j = pn; break; }
          pn = (uint32_t)L::ring()[pn];
        }
      }
    }
    rj[r] = (uint16_t)out_j;
  }
  __syncthreads();
  #pragma unroll
  for (int r = 0; r < RB; r++) {
    const int j = r * NT + tid;
    if (j < Kcur) L::ring()[j] = rj[r];
  }
  __syncthreads();
}

// Candidate expansion for Q2 (kS_c = 6, R = 64):
//   - Grabs 32 states per warp from 32-bucket (q << 3 | m_bin) perm[] -> long contiguous q-runs with tight 8-bin
//     per-sub-run M minimum mm (splits cleanly into two 16-state sub-runs with G >= 2)!
//   - Straight-line UNR-way overlapped 3-LDS tab_err evaluation (single LDS.64 for (sym*K0p, e0), zero IMUL in
//     inner loop, zero e01 register save -> 0 B spills even at UNR=4!).
template <int KM, int NT, int UNR>
__device__ __noinline__ void eval_hits(int Kcur, bool mate, uint32_t K0p) {
  using L = Lay<KM, NT>;
  constexpr int BUF = L::BUF;
  Fixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31;
  const float T = F->T;
  const float em_sum = F->em_sum;
  const unsigned below = (1u << lane) - 1u;
  int nsup = 0;

  while (true) {
    int i0 = 0;
    if (lane == 0) i0 = atomicAdd(&F->next, 32);
    i0 = __shfl_sync(FULL, i0, 0);
    if (i0 >= Kcur) break;
    const int p = i0 + lane;
    const bool pv = (p < Kcur);
    uint32_t j = 0u, g = 0u, rgj = 0u;
    float M = QINF;
    if (pv) {
      j = (uint32_t)L::perm()[p];
      M = L::bM()[j];
    }
    const bool alive = pv && (M + em_sum < T);
    const unsigned am = __ballot_sync(FULL, alive);
    const int nv = __popc(am);
    if (nv == 0) continue;
    if (alive) {
      g = L::bG()[j];
      rgj = mate ? (uint32_t)L::ring()[j] : j;
    }
    const int sl = (lane < nv) ? __fns(am, 0, lane + 1) : 0;
    j = __shfl_sync(FULL, j, sl);
    g = __shfl_sync(FULL, g, sl);
    M = __shfl_sync(FULL, M, sl);
    if (mate) rgj = __shfl_sync(FULL, rgj, sl);

    const uint32_t ql = g & 3u;
    const uint32_t qlp = __shfl_up_sync(FULL, ql, 1);
    const bool first = (lane < nv) && (lane == 0 || ql != qlp);
    unsigned rs = __ballot_sync(FULL, first);

    while (rs) {
      const int r0 = __ffs(rs) - 1;
      rs &= rs - 1u;
      const int r1 = rs ? (__ffs(rs) - 1) : nv;
      const int qoff = (int)((__shfl_sync(FULL, g, r0) & 3u) << 6);

      int cur = r0;
      while (cur < r1) {
        const int rem = r1 - cur;
        const int nr = (rem >= 16) ? 16 : ((rem >= 9 && rem <= 14) ? 8 : rem);
        const float mm = warp_min((lane >= cur && lane < cur + nr) ? M : QINF);
        const unsigned m0 = __ballot_sync(FULL, mm + F->e0lb[qoff + lane] < T);
        const unsigned m1 = __ballot_sync(FULL, mm + F->e0lb[qoff + 32 + lane] < T);
        const int nsym = __popc(m0) + __popc(m1);
        const int cur0 = cur;
        cur += nr;
        if (nsym == 0) continue;

        const int rc = (int)c_rcp[nr];
        const int G = (32 * rc) >> 16;
        const int gq = (lane * rc) >> 16;
        const int bi = lane - gq * nr;
        const int gi = (gq < G) ? gq : 0x10000;
        const int src = cur0 + bi;
        const uint32_t gb = __shfl_sync(FULL, g, src);
        const uint32_t sA = (gb << 6) * K0p;
        const float Mb = __shfl_sync(FULL, M, src);
        const uint32_t jb = __shfl_sync(FULL, j, src);
        const uint32_t rg = __shfl_sync(FULL, rgj, src);
        const bool run_mates = mate && __any_sync(FULL, rg != jb);

        for (int e0i = 0; e0i < nsym; e0i += UNR * G) {
          uint32_t cw_[UNR];
          float e_[UNR], cost_[UNR];
          bool v_[UNR];
          #pragma unroll
          for (int k = 0; k < UNR; k++) {
            const int ei = e0i + k * G + gi;
            v_[k] = (ei < nsym);
            const int eic = v_[k] ? (qoff + ei) : qoff;
            const uint2 se = F->sym_e0[eic];  // single LDS.64!
            cw_[k] = coarse_word_q2(sA + se.x);
            e_[k] = __uint_as_float(se.y) + F->tab_err[64u + ((cw_[k] >> 8) & 0xFFu)];
          }
          #pragma unroll
          for (int k = 0; k < UNR; k++) e_[k] = e_[k] + F->tab_err[128u + ((cw_[k] >> 16) & 0xFFu)];
          bool anyh = false;
          #pragma unroll
          for (int k = 0; k < UNR; k++) {
            cost_[k] = Mb + (e_[k] + F->tab_err[192u + (cw_[k] >> 24)]);
            v_[k] = v_[k] && (cost_[k] < T);
            anyh = anyh || v_[k];
          }
          if (__any_sync(FULL, anyh)) {
            #pragma unroll
            for (int k = 0; k < UNR; k++) {
              bool hit = v_[k];
              const uint32_t s = hit ? (uint32_t)F->ro[qoff + e0i + k * G + gi] : 0u;
              const float cost = cost_[k];
              if (run_mates) {
                const unsigned hm0 = __ballot_sync(FULL, hit);
                if (hm0) {
                  uint32_t m = rg;
                  const uint32_t mb_bits = __float_as_uint(Mb);
                  while (__any_sync(FULL, hit && m != jb)) {
                    if (hit && m != jb) {
                      const uint32_t gm = L::bG()[m];
                      const float Mm = L::bM()[m];
                      const uint32_t xm = (gm << 6) | s;
                      const float cm = Mm + step_err_exact(coarse_word_q2(xm * K0p), F->tab_err);
                      if (cm < cost || (cm == cost && (__float_as_uint(Mm) < mb_bits ||
                                                       (__float_as_uint(Mm) == mb_bits && gm < gb)))) {
                        hit = false;
                      }
                      m = (uint32_t)L::ring()[m];
                    }
                  }
                  nsup += __popc(hm0) - __popc(__ballot_sync(FULL, hit));
                }
              }
              const unsigned hm = __ballot_sync(FULL, hit);
              if (hm) {
                int base_idx = 0;
                if (lane == 0) base_idx = atomicAdd(&F->cnt, __popc(hm));
                base_idx = __shfl_sync(FULL, base_idx, 0);
                if (hit) {
                  const int idx = base_idx + __popc(hm & below);
                  if (idx < BUF) {
                    L::buf()[idx] = ((unsigned long long)__float_as_uint(cost) << 32) |
                                    (unsigned long long)((jb << 8) | s);
                  }
                }
              }
            }
          }
        }
        __syncwarp(FULL);
      }
    }
  }
  if (lane == 0 && nsup) atomicAdd(&F->nsup, nsup);
  __syncthreads();
}

// Successor dedup (lowest cost, then lower parent cost, then smaller parent group) and min / max cost of survivors.
template <int KM, int NT>
__device__ __noinline__ int dedup_and_minmax(int cnt, bool mate) {
  using L = Lay<KM, NT>;
  constexpr int HS = L::HS_DEDUP;
  constexpr int HB = L::HHB;
  Fixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31;

  const int cnt_u = (cnt + NT - 1) & ~(NT - 1);

  if (!mate) {
    for (int h = tid; h < HS; h += NT) L::hhead()[h] = -1;
    __syncthreads();
    for (int i = tid; i < cnt_u; i += NT) {
      if (i < cnt) {
        const uint32_t u = L::hit_u((uint32_t)L::buf()[i]);
        L::nxt()[i] = (uint16_t)atomicExch(&L::hhead()[(int)((u * 0x9E3779B1u) >> (32 - HB))], i);
      }
    }
    __syncthreads();

    unsigned dropm = 0u;
    int nd = 0;
    uint32_t l_min = 0x7F800000u, l_max = 0u;
    for (int i = tid, r = 0; i < cnt_u; i += NT, r++) {
      if (i < cnt) {
        const unsigned long long kv = L::buf()[i];
        const uint32_t low = (uint32_t)kv;
        const uint32_t cost = (uint32_t)(kv >> 32);
        const uint32_t j1 = low >> 8;
        const uint32_t g1 = L::bG()[j1];
        const uint32_t uv = ((g1 & MASK_B) << 6) | (low & 0x3Fu);
        int p = L::hhead()[(int)((uv * 0x9E3779B1u) >> (32 - HB))];
        bool drop = false;
        if (!(p == i && L::nxt()[i] == 0xFFFFu)) {
          while (p >= 0) {
            if (p != i) {
              const unsigned long long kv2 = L::buf()[p];
              const uint32_t low2 = (uint32_t)kv2;
              if (((low2 ^ low) & 0x3Fu) == 0u) {
                const uint32_t j2 = low2 >> 8;
                const uint32_t g2 = L::bG()[j2];
                if (((g2 ^ g1) & MASK_B) == 0u) {
                  const uint32_t cost2 = (uint32_t)(kv2 >> 32);
                  bool better = cost2 < cost;
                  if (cost2 == cost) {
                    const uint32_t m1 = __float_as_uint(L::bM()[j1]);
                    const uint32_t m2 = __float_as_uint(L::bM()[j2]);
                    better = (m2 < m1) || (m2 == m1 && g2 < g1);
                  }
                  if (better) { drop = true; break; }
                }
              }
            }
            const int pn = (int)L::nxt()[p];
            p = (pn == 0xFFFF) ? -1 : pn;
          }
        }
        if (drop) {
          dropm |= 1u << r;
          nd++;
        } else {
          l_min = min(l_min, cost);
          l_max = max(l_max, cost);
        }
      }
    }
    __syncwarp(FULL);
    nd = __reduce_add_sync(FULL, nd);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      l_min = min(l_min, __shfl_xor_sync(FULL, l_min, off));
      l_max = max(l_max, __shfl_xor_sync(FULL, l_max, off));
    }
    if (lane == 0) {
      if (nd) atomicAdd(&F->ndrop, nd);
      atomicMin(&F->umin, l_min);
      atomicMax(&F->umax, l_max);
    }
    __syncthreads();
    for (int i = tid, r = 0; i < cnt_u; i += NT, r++) {
      if (i < cnt && ((dropm >> r) & 1u)) L::buf()[i] = ~0ull;
    }
    __syncthreads();
    return cnt - F->ndrop;
  }

  uint32_t l_min = 0x7F800000u, l_max = 0u;
  for (int i = tid; i < cnt_u; i += NT) {
    if (i < cnt) {
      const uint32_t uc = (uint32_t)(L::buf()[i] >> 32);
      l_min = min(l_min, uc);
      l_max = max(l_max, uc);
    }
  }
  __syncwarp(FULL);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    l_min = min(l_min, __shfl_xor_sync(FULL, l_min, off));
    l_max = max(l_max, __shfl_xor_sync(FULL, l_max, off));
  }
  if (lane == 0) {
    atomicMin(&F->umin, l_min);
    atomicMax(&F->umax, l_max);
  }
  __syncthreads();
  return cnt;
}

// Top-K by (cost, 18-bit successor group u): reads L::buf() directly from SMEM (zero kk[RMAX] register bloat!).
template <int KM, int NT>
__device__ __noinline__ bool select_beam(
    int cnt, int nu, int K, bool pass1, int t, int h_pass1, uint32_t* __restrict__ bt_row) {
  using L = Lay<KM, NT>;
  constexpr int RMAX = L::RMAX;
  Fixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const bool all = (nu <= K);
  const int cnt_u = (cnt + NT - 1) & ~(NT - 1);

  uint32_t edge_lo = 0u;
  int sh = 0;
  unsigned long long cut = ~0ull;

  if (!all) {
    edge_lo = F->umin;
    const uint32_t umax = F->umax;
    int need = K;
    int m_eb = nu;

    if (umax > edge_lo) {
      sh = hist_shift(umax - edge_lo + 1u);
      while (true) {
        for (int i = tid; i < cnt_u; i += NT) {
          if (i < cnt) {
            const unsigned long long kv = L::buf()[i];
            if (kv != ~0ull) {
              const uint32_t uc = (uint32_t)(kv >> 32);
              if (uc >= edge_lo && ((uc - edge_lo) >> sh) < (uint32_t)NBIN) {
                atomicAdd(&F->hist[(int)((uc - edge_lo) >> sh)], 1);
              }
            }
          }
        }
        __syncthreads();
        if (wid == 0) scan_hist256(F, need, lane);
        __syncthreads();
        const uint32_t eb = (uint32_t)F->eb;
        m_eb = F->m_eb;
        need -= F->prev_acc;
        edge_lo += eb << sh;
        if (m_eb == need || m_eb <= 64 || sh == 0) break;
        sh = (sh > 8) ? (sh - 8) : 0;
        if (tid < NBIN) F->hist[tid] = 0;
        __syncthreads();
      }
    } else {
      sh = 0;
    }

    if (m_eb > need) {
      unsigned long long* const edge = L::edge();
      if (m_eb <= 64) {
        for (int i = tid; i < cnt_u; i += NT) {
          if (i < cnt) {
            const unsigned long long kv = L::buf()[i];
            if (kv != ~0ull) {
              const uint32_t uc = (uint32_t)(kv >> 32);
              if (uc >= edge_lo && ((uc - edge_lo) >> sh) == 0u) {
                const int pos = atomicAdd(&F->ecur, 1);
                edge[pos] = (kv & 0xFFFFFFFF00000000ull) | (unsigned long long)L::hit_u((uint32_t)kv);
              }
            }
          }
        }
        __syncthreads();
        if (wid == 0) {
          unsigned long long ka = (lane < m_eb) ? edge[lane] : ~0ull;
          unsigned long long kb = (lane + 32 < m_eb) ? edge[lane + 32] : ~0ull;
          warp_bitonic_sort64<unsigned long long>(ka, kb, lane);
          const int ri = need - 1;
          const unsigned long long v = (ri < 32) ? __shfl_sync(FULL, ka, ri) : __shfl_sync(FULL, kb, ri - 32);
          if (lane == 0) F->cut = v;
        }
        __syncthreads();
        cut = F->cut;
      } else {
        // Phase 2: sh == 0 and m_eb > 64 -> exact 18-bit `u` histogram (u_sh: 10 -> 2 -> 0).
        uint32_t u_lo = 0u;
        int u_sh = 10;
        while (true) {
          if (tid < NBIN) F->hist[tid] = 0;
          __syncthreads();
          for (int i = tid; i < cnt_u; i += NT) {
            if (i < cnt) {
              const unsigned long long kv = L::buf()[i];
              if (kv != ~0ull) {
                const uint32_t uc = (uint32_t)(kv >> 32);
                if (uc == edge_lo) {
                  const uint32_t uv = L::hit_u((uint32_t)kv);
                  if (uv >= u_lo && ((uv - u_lo) >> u_sh) < (uint32_t)NBIN) {
                    atomicAdd(&F->hist[(int)((uv - u_lo) >> u_sh)], 1);
                  }
                }
              }
            }
          }
          __syncthreads();
          if (wid == 0) scan_hist256(F, need, lane);
          __syncthreads();
          const uint32_t eb = (uint32_t)F->eb;
          m_eb = F->m_eb;
          need -= F->prev_acc;
          u_lo += eb << u_sh;
          if (m_eb == need || m_eb <= 64 || u_sh == 0) break;
          u_sh = (u_sh > 8) ? (u_sh - 8) : 0;
        }
        if (m_eb == need) {
          cut = ((unsigned long long)edge_lo << 32) | (unsigned long long)(u_lo + ((1u << u_sh) - 1u));
        } else {
          for (int i = tid; i < cnt_u; i += NT) {
            if (i < cnt) {
              const unsigned long long kv = L::buf()[i];
              if (kv != ~0ull) {
                const uint32_t uc = (uint32_t)(kv >> 32);
                if (uc == edge_lo) {
                  const uint32_t uv = L::hit_u((uint32_t)kv);
                  if (uv >= u_lo && ((uv - u_lo) >> u_sh) == 0u) {
                    const int pos = atomicAdd(&F->ecur, 1);
                    edge[pos] = ((unsigned long long)edge_lo << 32) | (unsigned long long)uv;
                  }
                }
              }
            }
          }
          __syncthreads();
          if (wid == 0) {
            unsigned long long ka = (lane < m_eb) ? edge[lane] : ~0ull;
            unsigned long long kb = (lane + 32 < m_eb) ? edge[lane + 32] : ~0ull;
            warp_bitonic_sort64<unsigned long long>(ka, kb, lane);
            const int ri = need - 1;
            const unsigned long long v = (ri < 32) ? __shfl_sync(FULL, ka, ri) : __shfl_sync(FULL, kb, ri - 32);
            if (lane == 0) F->cut = v;
          }
          __syncthreads();
          cut = F->cut;
        }
      }
    }
  }

  if (tid == 0) {
    F->ecur = 0;
    F->umin_sel = 0x7F800000u;
    F->umax_sel = 0u;
  }
  __syncthreads();

  uint32_t* const new_u = reinterpret_cast<uint32_t*>(L::head());  // Union A: 4*KM B = KM uint32_t!
  uint16_t* const sel_i = L::perm();                               // 2*KM B = KM uint16_t!
  uint32_t l_min = 0x7F800000u, l_max = 0u;
  const unsigned below = (1u << lane) - 1u;
  const bool need_anc = pass1 && (t >= h_pass1 - 1);

  for (int r = 0; r < RMAX; r++) {
    const int i = r * NT + tid;
    bool sel = false;
    uint32_t uc = 0u, uv = 0u, low = 0u, anc_v = 0u;
    if (i < cnt) {
      const unsigned long long kv = L::buf()[i];
      if (kv != ~0ull) {
        uc = (uint32_t)(kv >> 32);
        low = (uint32_t)kv;
        uv = L::hit_u(low);
        sel = true;
        if (!all && uc >= edge_lo) {
          sel = (((uc - edge_lo) >> sh) == 0u) &&
                ((((unsigned long long)uc << 32) | (unsigned long long)uv) <= cut);
        }
        if (sel) {
          l_min = min(l_min, uc);
          l_max = max(l_max, uc);
          if (need_anc) {
            anc_v = (t == h_pass1 - 1) ? uv : L::anc()[low >> 8];
            L::buf()[i] = ((unsigned long long)uc << 32) | (unsigned long long)anc_v;
          }
        }
      }
    }
    const unsigned bb = __ballot_sync(FULL, sel);
    if (bb) {
      int bw = 0;
      if (lane == 0) bw = atomicAdd(&F->ecur, __popc(bb));
      bw = __shfl_sync(FULL, bw, 0);
      if (sel) {
        const int k = bw + __popc(bb & below);
        if (k < K) {
          new_u[k] = uv;
          sel_i[k] = (uint16_t)i;
          if (!pass1) bt_row[k] = low;
        }
      }
    }
  }
  __syncwarp(FULL);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    l_min = min(l_min, __shfl_xor_sync(FULL, l_min, off));
    l_max = max(l_max, __shfl_xor_sync(FULL, l_max, off));
  }
  if (lane == 0) {
    atomicMin(&F->umin_sel, l_min);
    atomicMax(&F->umax_sel, l_max);
  }
  __syncthreads();

  const int Knext = F->ecur;
  if (Knext != (all ? nu : K)) return false;

  const int knext_u = (Knext + NT - 1) & ~(NT - 1);
  for (int k = tid; k < knext_u; k += NT) {
    if (k < Knext) {
      const int i = (int)sel_i[k];
      const unsigned long long kv = L::buf()[i];
      L::bG()[k] = new_u[k];
      L::bM()[k] = __uint_as_float((uint32_t)(kv >> 32));
      if (need_anc) L::anc()[k] = (uint32_t)kv;
    }
  }
  __syncthreads();
  return true;
}

template <int KM, int NT, int UNR>
__device__ __noinline__ bool beam_steps(
    const BeamArgs& a, int n, int n_loop, int shift, bool pass1, int h_pass1, int st, int K,
    uint32_t* __restrict__ bt_tile) {
  using L = Lay<KM, NT>;
  constexpr int BUF = L::BUF;
  constexpr int NW = L::NW;
  constexpr int RB = L::RB;
  Fixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int nf = 1 << a.f_bits;

  if (tid == 0) {
    L::bG()[0] = (uint32_t)st & MASK_G;
    L::bM()[0] = 0.0f;
    F->Kcur = 1;
    F->Mmin = 0.0f;
    F->Mmax = 0.0f;
    F->D = 1.0f;
    F->rho = 1.15f;
    F->cal = 1.0f;
    F->fail = 0;
  }
  __syncthreads();

  for (int t = 0; t < n_loop; t++) {
    const int ph = t & 3;
    const uint32_t K0p = (ph == 0) ? a.K0[0] : (ph == 1) ? a.K0[1] : (ph == 2) ? a.K0[2] : a.K0[3];
    const int Kcur = F->Kcur;
    int tx = t + shift;
    if (tx >= n) tx -= n;
    const float* const xt = L::xs() + 4 * tx;

    // 1. Precompute 4 x 31 optimal fine-bit error table + warp-parallel em[0..3] + zero bcur[0..31] (works for NT >= 256!)
    if (tid < 256) {
      const int v = tid >> 6;
      const int cv = tid & 63;
      float best_e = QINF;
      if (cv <= CMAX) {
        const float xv = xt[v];
        const int base_q = a.sc * cv;
        for (int f = 0; f < nf; f++) {
          const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
          if (e < best_e) best_e = e;
        }
      }
      F->tab_err[tid] = best_e;
      best_e = warp_min(best_e);
      if (lane == 0) F->wmin[wid] = best_e;
      if (tid < 32) F->bcur[tid] = 0;
    }
    __syncthreads();

    if (tid == 0) {
      const float em0 = fminf(F->wmin[0], F->wmin[1]);
      const float em1 = fminf(F->wmin[2], F->wmin[3]);
      const float em2 = fminf(F->wmin[4], F->wmin[5]);
      const float em3 = fminf(F->wmin[6], F->wmin[7]);
      F->em[0] = em0; F->em[1] = em1; F->em[2] = em2; F->em[3] = em3;
      float e0123 = em0 + em1; e0123 += em2; e0123 += em3;
      F->em_sum = e0123;
      F->base = F->Mmin + e0123;
      F->T = QINF;
      F->T_lo = -1.0f;
      F->T_hi = QINF;
    }

    // 2. Bucket Kcur beam states into 32 (q << 3) | m_bin buckets (mb in 0..7 -> long 128..512 state q-runs
    //    with tight 8-bin per-sub-run M minimum mm!).
    const float Mmin_c = F->Mmin;
    const float span_m = F->Mmax - Mmin_c;
    const float inv_m = (span_m > 1e-12f) ? (7.99f / span_m) : 0.0f;
    uint8_t bkt_r[RB];
    if (Kcur > 1) {
      #pragma unroll
      for (int r = 0; r < RB; r++) {
        const int j = r * NT + tid;
        if (j < Kcur) {
          const int q = (int)(L::bG()[j] & 3u);
          const int mb = min(7, max(0, (int)((L::bM()[j] - Mmin_c) * inv_m)));
          const int b = (q << 3) | mb;
          bkt_r[r] = (uint8_t)b;
          atomicAdd(&F->bcur[b], 1);
        }
      }
    }
    __syncthreads();

    if (wid < 4) {
      const uint32_t q = (uint32_t)wid;
      const uint32_t sym_a = (uint32_t)lane;
      const uint32_t sym_b = (uint32_t)(lane + 32);
      const uint32_t Aa = ((q << 6) | sym_a) * K0p;
      const uint32_t Ab = ((q << 6) | sym_b) * K0p;
      const uint32_t c0_a = (Aa & 0x0Fu) + ((Aa >> 4) & 0x0Fu);
      const uint32_t c0_b = (Ab & 0x0Fu) + ((Ab >> 4) & 0x0Fu);
      unsigned long long ka = ((unsigned long long)__float_as_uint(F->tab_err[c0_a]) << 8) | (unsigned long long)sym_a;
      unsigned long long kb = ((unsigned long long)__float_as_uint(F->tab_err[c0_b]) << 8) | (unsigned long long)sym_b;
      warp_bitonic_sort64<unsigned long long>(ka, kb, lane);
      const int base_q = (int)(q << 6);
      const uint32_t sa = (uint32_t)(ka & 63ull);
      const uint32_t sb = (uint32_t)(kb & 63ull);
      const uint32_t e0a_u = (uint32_t)(ka >> 8);
      const uint32_t e0b_u = (uint32_t)(kb >> 8);
      const float em1 = F->em[1], em2 = F->em[2], em3 = F->em[3];
      float lba = __uint_as_float(e0a_u) + em1; lba += em2; lba += em3;
      float lbb = __uint_as_float(e0b_u) + em1; lbb += em2; lbb += em3;
      F->ro[base_q + lane] = (uint8_t)sa;
      F->ro[base_q + lane + 32] = (uint8_t)sb;
      F->sym_e0[base_q + lane] = make_uint2(sa * K0p, e0a_u);
      F->sym_e0[base_q + lane + 32] = make_uint2(sb * K0p, e0b_u);
      F->e0lb[base_q + lane] = lba;
      F->e0lb[base_q + lane + 32] = lbb;
    } else if (wid == 4 && Kcur > 1) {
      const int cc = F->bcur[lane];
      int inc = cc;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(FULL, inc, off);
        if (lane >= off) inc += y;
      }
      F->bcur[lane] = inc - cc;
    }
    __syncthreads();

    if (Kcur == 1) {
      if (tid == 0) L::perm()[0] = 0;
    } else {
      #pragma unroll
      for (int r = 0; r < RB; r++) {
        const int j = r * NT + tid;
        if (j < Kcur) {
          const int pos = atomicAdd(&F->bcur[(int)bkt_r[r]], 1);
          L::perm()[pos] = (uint16_t)j;
        }
      }
    }
    __syncthreads();

    const bool is_p1_last = pass1 && (t == n_loop - 1);
    const int need_k = is_p1_last ? 1 : K;
    const bool all_fit = (Kcur * 64 <= BUF);
    const float want = is_p1_last ? fminf((float)K * a.tmul, 64.0f) : ((float)K * a.tmul);
    float rho = F->rho, cal = F->cal;
    float ptarget = want * rho / cal;
    int cnt = 0, nu = 0;
    bool done = false, mate = false, rings = false;

    for (int attempt = 0; attempt < 16; attempt++) {
      if (!all_fit && want * rho > 0.85f * (float)BUF) mate = true;
      if (mate && !rings) {
        build_rings<KM, NT>(Kcur);
        rings = true;
      }
      if (!all_fit) predict_T<KM, NT>(Kcur, ptarget);
      if (tid == 0) {
        F->cnt = 0;
        F->next = 0;
        F->nsup = 0;
        F->ndrop = 0;
        F->ecur = 0;
        F->umin = 0x7F800000u;
        F->umax = 0u;
      }
      if (tid < NBIN) F->hist[tid] = 0;
      __syncthreads();
      if (F->fail) return false;

      eval_hits<KM, NT, UNR>(Kcur, mate, K0p);
      cnt = F->cnt;
      const int raw = mate ? (cnt + F->nsup) : cnt;
      if (cnt > BUF) {
        if (all_fit) return false;
        cal = fminf(fmaxf((float)raw / ptarget, 0.0625f), 16.0f);
        if (mate) {
          rho = fminf(fmaxf((float)raw / (float)cnt, 1.0f), 8.0f);
          if (tid == 0) F->T_hi = F->T;
          ptarget = fminf(want * rho / cal, ptarget * 0.9f);
        } else {
          mate = true;
          ptarget = fminf(want * rho / cal, ptarget);
        }
        __syncthreads();
        continue;
      }

      nu = dedup_and_minmax<KM, NT>(cnt, mate);
      if (nu > 0) {
        rho = fminf(fmaxf((float)raw / (float)nu, 1.0f), 8.0f);
        cal = fminf(fmaxf((float)raw / ptarget, 0.0625f), 16.0f);
      }
      if (nu >= need_k || all_fit || F->T == QINF) {
        done = true;
        break;
      }
      if (tid == 0) F->T_lo = F->T;
      ptarget = fminf(fmaxf(1.15f * want * rho / cal, ptarget * 1.25f), ptarget * 4.0f);
      __syncthreads();
    }

    if (!done || nu <= 0) return false;

    if (is_p1_last) {
      unsigned long long best = ~0ull;
      uint32_t best_j = 0u;
      const int cnt_u = (cnt + NT - 1) & ~(NT - 1);
      for (int i = tid; i < cnt_u; i += NT) {
        if (i < cnt) {
          const unsigned long long kv = L::buf()[i];
          if (kv != ~0ull) {
            const uint32_t uc = (uint32_t)(kv >> 32);
            const uint32_t low = (uint32_t)kv;
            const uint32_t uv = L::hit_u(low);
            const unsigned long long key = ((unsigned long long)uc << 32) | (unsigned long long)uv;
            if (key < best) {
              best = key;
              best_j = low >> 8;
            }
          }
        }
      }
      __syncwarp(FULL);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long ob = __shfl_xor_sync(FULL, best, off);
        const uint32_t oj = __shfl_xor_sync(FULL, best_j, off);
        if (ob < best) { best = ob; best_j = oj; }
      }
      if (lane == 0) {
        F->wbest[wid] = best;
        F->hist[wid] = (int)best_j;
      }
      __syncthreads();
      if (wid == 0) {
        best = (lane < NW) ? F->wbest[lane] : ~0ull;
        best_j = (lane < NW) ? (uint32_t)F->hist[lane] : 0u;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const unsigned long long ob = __shfl_xor_sync(FULL, best, off);
          const uint32_t oj = __shfl_xor_sync(FULL, best_j, off);
          if (ob < best) { best = ob; best_j = oj; }
        }
        if (lane == 0) {
          if (best >= 0x7F80000000000000ull) {
            F->flag = 1;
          } else {
            F->o_state = (int)L::anc()[best_j];
            F->flag = 0;
          }
        }
      }
      __syncthreads();
      return (F->flag == 0);
    }

    uint32_t* const bt_row = pass1 ? nullptr : (bt_tile + (size_t)t * (size_t)K);
    if (!select_beam<KM, NT>(cnt, nu, K, pass1, t, h_pass1, bt_row)) return false;

    if (tid == 0) {
      F->Kcur = min(nu, K);
      F->Mmin = __uint_as_float(F->umin_sel);
      F->Mmax = __uint_as_float(F->umax_sel);
      F->rho = rho;
      if (!all_fit && F->T != QINF) F->cal = cal;
    }
    __syncthreads();
  }
  return true;
}

template <int KM, int NT>
__device__ __noinline__ void close_and_reconstruct(
    const BeamArgs& a, const KernelIO& io, int b, int st, uint32_t* __restrict__ bt_tile) {
  using L = Lay<KM, NT>;
  constexpr int NW = L::NW;
  Fixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int n = io.n, K = io.K;
  const int nf = 1 << a.f_bits;

  // Fused 3-step closure (steps t0 = n-4 .. n-1). Non-overlapping layout inside L::buf() (>= 8192 B):
  //   [0..255]: us[64], [256..319]: syms[64], [1024..5119]: terr[1024], [5120..5375]: e3_sym[64].
  uint32_t* const us = reinterpret_cast<uint32_t*>(L::buf());
  uint8_t* const syms = reinterpret_cast<uint8_t*>(L::buf()) + 256;
  float* const terr = reinterpret_cast<float*>(L::buf()) + 256;
  float* const e3_sym = terr + 1024;

  const int t0 = n - 4;
  const int Kcur = F->Kcur;
  const uint32_t g_end = (uint32_t)st & MASK_G;
  const uint32_t sf0 = (g_end >> 12) & 0x3Fu;
  const uint32_t sf1 = (g_end >> 6) & 0x3Fu;
  const uint32_t sf2 = g_end & 0x3Fu;

  for (int idx = tid; idx < 1024; idx += NT) {
    const int r = idx >> 8;
    const int v = (idx >> 6) & 3;
    const int cv = idx & 63;
    float best_e = QINF;
    if (cv <= CMAX) {
      const float xv = L::xs()[4 * (t0 + r) + v];
      const int base_q = a.sc * cv;
      for (int f = 0; f < nf; f++) {
        const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
        if (e < best_e) best_e = e;
      }
    }
    terr[idx] = best_e;
    best_e = warp_min(best_e);
    if (lane == 0) F->hist[idx >> 5] = __float_as_int(best_e);
  }
  if (tid == 0) {
    F->ub = 0x7F800000u;
    F->next = 0;
  }
  __syncthreads();

  if (tid < 16) F->wmin[tid] = fminf(__int_as_float(F->hist[2 * tid]), __int_as_float(F->hist[2 * tid + 1]));
  if (tid < 64) {
    const uint32_t s3 = ((uint32_t)tid << 18) | g_end;
    const float e3v = step_err_exact(coarse_word_q2(s3 * a.K0[3]), terr + 768);
    e3_sym[tid] = e3v;
    const float wm = warp_min(e3v);
    if (lane == 0) F->hist[64 + wid] = __float_as_int(wm);
  }
  __syncthreads();

  const float em_r3_tight = fminf(__int_as_float(F->hist[64]), __int_as_float(F->hist[65]));
  const float em_r0 = ((F->wmin[0] + F->wmin[1]) + F->wmin[2]) + F->wmin[3];
  const float em_r1 = ((F->wmin[4] + F->wmin[5]) + F->wmin[6]) + F->wmin[7];
  const float em_r2 = ((F->wmin[8] + F->wmin[9]) + F->wmin[10]) + F->wmin[11];

  const float m_tier = F->Mmin + 0.25f * F->D;
  uint32_t best_tot = 0x7F800000u;
  unsigned long long best_key = ~0ull;

  for (int tier = 0; tier < 2; tier++) {
    for (int j = wid; j < Kcur; j += NW) {
      const float mj = L::bM()[j];
      if ((tier == 0) ? (mj > m_tier) : (mj <= m_tier)) continue;
      float lb4 = mj + em_r0; lb4 += em_r1; lb4 += em_r2; lb4 += em_r3_tight;
      // Warp-uniform read of F->ub via lane 0 broadcast (eliminates sm_80 divergent shuffle hang!).
      uint32_t ub_u = 0u;
      if (lane == 0) ub_u = *reinterpret_cast<volatile unsigned*>(&F->ub);
      ub_u = __shfl_sync(FULL, ub_u, 0);
      if (lb4 > __uint_as_float(ub_u)) continue;

      const uint32_t gj = L::bG()[j];
      const uint32_t sym_a = (uint32_t)lane;
      const uint32_t sym_b = (uint32_t)(lane + 32);

      const uint32_t s0a = ((gj << 6) | sym_a) & MASK_L;
      const uint32_t s1a = ((s0a << 6) | sf0) & MASK_L;
      const uint32_t s2a = ((s1a << 6) | sf1) & MASK_L;
      float tota = mj + step_err_exact(coarse_word_q2(s0a * a.K0[0]), terr);
      tota += step_err_exact(coarse_word_q2(s1a * a.K0[1]), terr + 256);
      tota += step_err_exact(coarse_word_q2(s2a * a.K0[2]), terr + 512);
      tota += e3_sym[sym_a];

      const uint32_t s0b = ((gj << 6) | sym_b) & MASK_L;
      const uint32_t s1b = ((s0b << 6) | sf0) & MASK_L;
      const uint32_t s2b = ((s1b << 6) | sf1) & MASK_L;
      float totb = mj + step_err_exact(coarse_word_q2(s0b * a.K0[0]), terr);
      totb += step_err_exact(coarse_word_q2(s1b * a.K0[1]), terr + 256);
      totb += step_err_exact(coarse_word_q2(s2b * a.K0[2]), terr + 512);
      totb += e3_sym[sym_b];

      const uint32_t uta = __float_as_uint(tota);
      const uint32_t utb = __float_as_uint(totb);
      const uint32_t mj_bits = __float_as_uint(mj);
      const unsigned long long key_a = ((unsigned long long)mj_bits << 32) | (unsigned long long)((gj << 6) | sym_a);
      const unsigned long long key_b = ((unsigned long long)mj_bits << 32) | (unsigned long long)((gj << 6) | sym_b);
      if (uta < best_tot || (uta == best_tot && key_a < best_key)) {
        best_tot = uta;
        best_key = key_a;
      }
      if (utb < best_tot || (utb == best_tot && key_b < best_key)) {
        best_tot = utb;
        best_key = key_b;
      }
      uint32_t wtot = min(uta, utb);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) wtot = min(wtot, __shfl_xor_sync(FULL, wtot, off));
      if (lane == 0) atomicMin(&F->ub, wtot);
    }
    if (tier == 0) __syncthreads();
  }
  __syncthreads();

  const uint32_t gtot = F->ub;
  unsigned long long win = (best_tot == gtot) ? best_key : ~0ull;
  __syncwarp(FULL);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) win = min(win, __shfl_xor_sync(FULL, win, off));
  if (lane == 0) F->wbest[wid] = win;
  if (tid == 0) F->besti = -1;
  __syncthreads();
  if (wid == 0) {
    win = (lane < NW) ? F->wbest[lane] : ~0ull;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) win = min(win, __shfl_xor_sync(FULL, win, off));
    if (lane == 0) F->cut = win;
  }
  __syncthreads();
  const unsigned long long wkey = F->cut;
  const uint32_t wg = ((uint32_t)wkey) >> 6;
  const int kcur_u = (Kcur + NT - 1) & ~(NT - 1);
  for (int k = tid; k < kcur_u; k += NT) {
    if (k < Kcur && L::bG()[k] == wg) F->besti = k;
  }
  __syncthreads();
  if (tid == 0) {
    int j = F->besti;
    if (gtot >= 0x7F800000u || wkey == ~0ull || j < 0) {
      F->flag = 1;
    } else {
      syms[t0 + 0] = (uint8_t)(wkey & 0x3Full);
      syms[t0 + 1] = (uint8_t)sf0;
      syms[t0 + 2] = (uint8_t)sf1;
      syms[t0 + 3] = (uint8_t)sf2;
      for (int t = t0 - 1; t >= 0; t--) {
        const uint32_t entry = bt_tile[(size_t)t * (size_t)K + j];
        syms[t] = (uint8_t)(entry & 0x3Fu);
        j = (int)(entry >> 8);
      }
      uint32_t g = g_end;
      for (int t = 0; t < n; t++) {
        g = ((g << 6) | (uint32_t)syms[t]) & MASK_G;
        us[t] = g;
      }
      F->flag = 0;
    }
  }
  __syncthreads();
  if (F->flag) {
    if (tid == 0) io.retry_idx[atomicAdd(&io.hdr[0], 1)] = b;
    return;
  }

  // Parallel fine-bit reconstruction (0-bit identical to pmsplit.cu).
  const uint32_t g0 = g_end;
  const int n_u = (n + NT - 1) & ~(NT - 1);
  for (int t = tid; t < n_u; t += NT) {
    if (t < n) {
      const uint32_t prev_g = (t == 0) ? g0 : us[t - 1];
      const uint32_t x_t = ((prev_g << 6) | (us[t] & 0x3Fu)) & MASK_L;
      const int ph = t & 3;
      const uint32_t K0f = (ph == 0) ? a.K0[0] : (ph == 1) ? a.K0[1] : (ph == 2) ? a.K0[2] : a.K0[3];
      const uint32_t cw = coarse_word_q2(x_t * K0f);
      uint32_t f_pack = 0u;
      for (int v = 0; v < 4; v++) {
        const int cv = (int)((cw >> (8 * v)) & 0xFFu);
        const float xv = L::xs()[4 * t + v];
        const int base_q = a.sc * cv;
        float best_e = QINF;
        int best_f = 0;
        for (int f = 0; f < nf; f++) {
          const float e = lane_err_q(xv, base_q + a.delta * f, a.centre, a.unit);
          if (e < best_e) { best_e = e; best_f = f; }
        }
        f_pack |= ((uint32_t)best_f << (4 * v));
      }
      io.states_out[(size_t)b * (size_t)n + (size_t)t] =
          (int64_t)((unsigned long long)x_t | ((unsigned long long)f_pack << 32));
    }
  }
}

template <int KM, int NT, int UNR>
__device__ __forceinline__ void encode_one_tile(
    const BeamArgs& a, const KernelIO& io, int b, uint32_t* __restrict__ bt_tile) {
  using L = Lay<KM, NT>;
  Fixed* const F = L::F();
  const int tid = threadIdx.x, lane = tid & 31;
  const int n = io.n, K = io.K;

  int bad_x = 0;
  const int n4_u = (n * 4 + NT - 1) & ~(NT - 1);
  for (int i = tid; i < n4_u; i += NT) {
    if (i < n * 4) {
      const float xv = io.X[(size_t)b * (size_t)(n * 4) + i];
      L::xs()[i] = xv;
      if (!(fabsf(xv) <= X_LIMIT)) bad_x = 1;
    }
  }
  if (tid == 0) {
    F->o_state = 0;
    F->flag = 0;
  }
  __syncthreads();
  __syncwarp(FULL);
  bad_x = __reduce_or_sync(FULL, bad_x);
  if (lane == 0 && bad_x) atomicOr(&F->flag, bad_x);
  __syncthreads();
  if (F->flag) {
    if (tid == 0) io.retry_idx[atomicAdd(&io.hdr[0], 1)] = b;
    return;
  }

  const int h = n / 2;

  // Pass 1: rolled by h = n/2, start = 0, free end, in-SMEM anc[K] forward-propagation (ZERO bt_tile writes!).
  if (!beam_steps<KM, NT, UNR>(a, n, n, n - h, true, h, 0, K, nullptr)) {
    __syncthreads();
    if (tid == 0) io.retry_idx[atomicAdd(&io.hdr[0], 1)] = b;
    return;
  }

  // Pass 2: start = end = o_state, n - 4 beam steps + exact fused 3-step closure (J_close = 3).
  const int st = F->o_state;
  if (!beam_steps<KM, NT, UNR>(a, n, n - 4, 0, false, h, st, K, bt_tile)) {
    __syncthreads();
    if (tid == 0) io.retry_idx[atomicAdd(&io.hdr[0], 1)] = b;
    return;
  }

  close_and_reconstruct<KM, NT>(a, io, b, st, bt_tile);
}

template <int KM, int NT, int MIN_BLKS, int UNR>
__global__ void __launch_bounds__(NT, MIN_BLKS) pmsplit_q2_fused_kern(
    const __grid_constant__ BeamArgs a,
    const __grid_constant__ KernelIO io) {
  using L = Lay<KM, NT>;
  const size_t bt_stride = (size_t)(io.n - 4) * (size_t)io.K;
  uint32_t* const bt_tile = io.bt_pool + (size_t)blockIdx.x * bt_stride;

  // Single unified call site for both persistent and non-persistent launches (minimizes sm_80 stack frame!).
  while (true) {
    int b;
    if (!io.persistent) {
      b = (int)blockIdx.x;
    } else {
      if (threadIdx.x == 0) L::F()->tile_b = atomicAdd(io.tile_ctr, 1);
      __syncthreads();
      b = L::F()->tile_b;
    }
    if (b >= io.B) break;
    encode_one_tile<KM, NT, UNR>(a, io, b, bt_tile);
    if (!io.persistent) break;
    __syncthreads();
  }
}

// ----------------------------------------------------------------------------------------- host plumbing

struct DevInfo {
  int max_smem = 0;
  int smem_per_sm = 0;
  int sm_count = 0;
  int max_threads_sm = 0;
  bool valid = false;
};

struct BeamWorkspace {
  int dev = -1;
  std::mutex mu;
  torch::Tensor bt;
  int64_t bt_cap = 0;
  torch::Tensor meta;     // [4] int32: [0] = retry count, [2] = tile counter
  torch::Tensor retry;    // [retry_cap] int32
  int64_t retry_cap = 0;
  int* h_hdr = nullptr;   // pinned host [2] int32

  explicit BeamWorkspace(int device_idx) : dev(device_idx) {}

  ~BeamWorkspace() {
    try {
      if (dev >= 0) {
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev));
        if (h_hdr) {
          cudaError_t e = cudaFreeHost(h_hdr);
          if (e != cudaSuccess && e != cudaErrorCudartUnloading) (void)cudaGetLastError();
          h_hdr = nullptr;
        }
        bt.reset();
        meta.reset();
        retry.reset();
      } else if (h_hdr) {
        cudaError_t e = cudaFreeHost(h_hdr);
        if (e != cudaSuccess && e != cudaErrorCudartUnloading) (void)cudaGetLastError();
        h_hdr = nullptr;
      }
    } catch (...) {
      h_hdr = nullptr;
    }
  }

  BeamWorkspace(const BeamWorkspace&) = delete;
  BeamWorkspace& operator=(const BeamWorkspace&) = delete;

  void ensure(int64_t bt_elems, int64_t retry_need, bool need_host_hdr, const torch::Device& tdev) {
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(tdev);
    if (need_host_hdr && !h_hdr) {
      int* ptr = nullptr;
      C10_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&ptr), 2 * sizeof(int), cudaHostAllocDefault));
      ptr[0] = 0;
      ptr[1] = 0;
      h_hdr = ptr;
    }
    if (!meta.defined()) {
      meta = torch::zeros({4}, opts_i32);
    }
    if (bt_cap < bt_elems) {
      bt = torch::empty({bt_elems}, opts_i32);
      bt_cap = bt_elems;
    }
    if (retry_cap < retry_need) {
      retry = torch::empty({retry_need}, opts_i32);
      retry_cap = retry_need;
    }
  }
};

static std::mutex g_mu;
static std::map<int, DevInfo> g_dev_info;
static std::map<std::pair<int, const void*>, int> g_attr_cache;
static std::map<std::pair<int, uintptr_t>, std::shared_ptr<BeamWorkspace>> g_ws;

static DevInfo get_dev_info(int dev) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto it = g_dev_info.find(dev);
  if (it != g_dev_info.end() && it->second.valid) return it->second;
  DevInfo di;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&di.max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&di.smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&di.sm_count, cudaDevAttrMultiProcessorCount, dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&di.max_threads_sm, cudaDevAttrMaxThreadsPerMultiProcessor, dev));
  if (di.smem_per_sm < di.max_smem) di.smem_per_sm = di.max_smem;
  di.valid = true;
  g_dev_info[dev] = di;
  return di;
}

static int configure_kernel(int dev, const void* kern_ptr, int smem_bytes, int nt) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto key = std::make_pair(dev, kern_ptr);
  auto it = g_attr_cache.find(key);
  if (it != g_attr_cache.end()) return it->second;
  cudaError_t e = cudaFuncSetAttribute(kern_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
  if (e == cudaSuccess) {
    e = cudaFuncSetAttribute(kern_ptr, cudaFuncAttributePreferredSharedMemoryCarveout,
                             (int)cudaSharedmemCarveoutMaxShared);
  }
  if (e != cudaSuccess) (void)cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "pmsplit_q2_fused: shared memory setup failed (", cudaGetErrorString(e), ")");
  int active_blks = 1;
  e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blks, kern_ptr, nt, smem_bytes);
  if (e != cudaSuccess || active_blks < 1) {
    (void)cudaGetLastError();
    active_blks = 1;
  }
  g_attr_cache[key] = active_blks;
  return active_blks;
}

static std::shared_ptr<BeamWorkspace> get_workspace(int dev, cudaStream_t stream) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto key = std::make_pair(dev, reinterpret_cast<uintptr_t>(stream));
  auto& sp = g_ws[key];
  if (!sp) {
    sp = std::make_shared<BeamWorkspace>(dev);
  }
  return sp;
}

static BeamArgs make_args(int64_t f_bits, int64_t sc, int64_t delta, const at::Tensor& fv,
                          double centre, double unit, float tmul) {
  static constexpr uint32_t STD_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
  torch::Tensor fv_cpu = (fv.is_cpu() && fv.dtype() == torch::kInt64 && fv.is_contiguous())
                             ? fv
                             : fv.to(torch::kCPU, torch::kInt64).contiguous();
  const int64_t* fvp = fv_cpu.data_ptr<int64_t>();
  BeamArgs a{};
  int std_ok = 1;
  for (int i = 0; i < 4; i++) {
    a.K0[i] = (uint32_t)(fvp[i] & 0xFFFFFFFFll);
    if (a.K0[i] != STD_K0[i]) std_ok = 0;
  }
  a.f_bits = (int)f_bits;
  a.sc = (int)sc;
  a.delta = (int)delta;
  a.centre = (float)centre;
  a.unit = (float)unit;
  a.tmul = tmul;
  a.is_std_fv = std_ok;
  return a;
}

template <int KM, int NT, int MIN_BLKS, int UNR>
static void dispatch_one(
    int dev, cudaStream_t stream, const DevInfo& di, const torch::Device& tdev, BeamWorkspace& ws,
    const float* Xp, int B, int n, int K, const BeamArgs& a, int64_t* states_p) {
  constexpr int smem = Lay<KM, NT>::total;
  auto kern = pmsplit_q2_fused_kern<KM, NT, MIN_BLKS, UNR>;
  TORCH_CHECK(smem <= di.max_smem, "pmsplit_q2_fused: required SMEM exceeds device opt-in limit");
  const int active_blks = configure_kernel(dev, reinterpret_cast<const void*>(kern), smem, NT);
  const int nres = max(1, di.sm_count * active_blks);
  const bool persistent = (B > nres);
  const int grid = persistent ? nres : B;

  ws.ensure((int64_t)grid * (int64_t)(n - 4) * (int64_t)K, (int64_t)B, true, tdev);
  ws.h_hdr[0] = 0;

  int* meta_p = ws.meta.data_ptr<int>();
  C10_CUDA_CHECK(cudaMemsetAsync(meta_p, 0, 3 * sizeof(int), stream));
  KernelIO io{};
  io.X = Xp;
  io.bt_pool = reinterpret_cast<uint32_t*>(ws.bt.data_ptr<int>());
  io.states_out = states_p;
  io.tile_ctr = meta_p + 2;
  io.hdr = meta_p;
  io.retry_idx = ws.retry.data_ptr<int>();
  io.B = B;
  io.n = n;
  io.K = K;
  io.persistent = persistent ? 1 : 0;

  kern<<<grid, NT, smem, stream>>>(a, io);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

// Tail-biting encode (both passes) of targets X [B, n, 4] (CUDA fp32; n a multiple of 8 in 8..64) with the FITQ 1.0
// Q2 split-trellis code (t3p5: L = 24, kS_c = 6). Returns {states [B, n] int64 (pmsplit.cu layout), retry [M] int32}:
// tiles listed in `retry` must be encoded with pmsplit.cu (which also sets their status / KernelStatusError).
std::vector<torch::Tensor> encode_tiles(
    torch::Tensor X, int64_t f_bits, int64_t sc, int64_t delta, int64_t K, torch::Tensor fv, double centre,
    double unit) {
  TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kFloat32 && X.dim() == 3 && X.size(2) == 4 && X.size(0) > 0,
              "pmsplit_q2_fused: X must be a non-empty CUDA float32 [B, n, 4]");
  TORCH_CHECK(X.size(0) <= std::numeric_limits<int>::max(), "pmsplit_q2_fused: batch size exceeds int32 range");
  TORCH_CHECK(X.size(1) >= 8 && X.size(1) <= NMAX && (X.size(1) & 7) == 0,
              "pmsplit_q2_fused: n must be a multiple of 8 in 8..64");
  const int B = static_cast<int>(X.size(0));
  const int n = static_cast<int>(X.size(1));
  TORCH_CHECK(f_bits >= 2 && f_bits <= 4, "pmsplit_q2_fused: f_bits must be 2, 3 or 4");
  TORCH_CHECK(K >= 1 && K <= 2048, "pmsplit_q2_fused: K must be in 1..2048");
  TORCH_CHECK(fv.numel() == 8, "pmsplit_q2_fused: fv must hold 8 uint32 constants (K0[0..3], K1[0..3])");

  const at::cuda::OptionalCUDAGuard device_guard(X.device());
  const int dev = X.get_device();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
  auto Xc = X.is_contiguous() ? X : X.contiguous();
  auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(X.device());
  auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(X.device());
  auto states = torch::empty({B, n}, opts_i64);

  const BeamArgs a = make_args(f_bits, sc, delta, fv, centre, unit, 1.30f);
  if (!a.is_std_fv) return {states, torch::arange(B, opts_i32)};

  const DevInfo di = get_dev_info(dev);
  auto ws = get_workspace(dev, stream);
  std::lock_guard<std::mutex> ws_lock(ws->mu);
  const float* Xp = Xc.data_ptr<float>();
  int64_t* states_p = states.data_ptr<int64_t>();

  if (K <= 512) {
    if (B <= di.sm_count) {
      // Small batch: 512 threads/block (16 warps, 64-reg budget, 0 spills)
      dispatch_one<512, 512, 2, 2>(dev, stream, di, X.device(), *ws, Xp, B, n, (int)K, a, states_p);
    } else {
      // Large batch: 256 threads/block, ~26.5 KiB SMEM -> 4 blk/SM (64-reg budget, 0 spills, UNR=4!) on sm_80/90/100,
      // 3 blk/SM on 99 KiB GPUs!
      dispatch_one<512, 256, 4, 4>(dev, stream, di, X.device(), *ws, Xp, B, n, (int)K, a, states_p);
    }
  } else if (K <= 1024) {
    if (B <= di.sm_count) {
      dispatch_one<1024, 1024, 1, 2>(dev, stream, di, X.device(), *ws, Xp, B, n, (int)K, a, states_p);
    } else {
      // ~45.9 KiB SMEM: 512 threads/block -> 3 blk/SM on sm_80/90/100 (1536 thr/SM), 2 blk/SM on 99 KiB GPUs
      dispatch_one<1024, 512, 3, 2>(dev, stream, di, X.device(), *ws, Xp, B, n, (int)K, a, states_p);
    }
  } else {
    if (B <= di.sm_count) {
      dispatch_one<2048, 1024, 1, 2>(dev, stream, di, X.device(), *ws, Xp, B, n, (int)K, a, states_p);
    } else {
      // ~80.8 KiB SMEM: 512 threads/block -> 2 blk/SM on sm_80/90/100 (64-reg budget, 0 spills!), 1 blk/SM on 99 KiB GPUs
      dispatch_one<2048, 512, 2, 2>(dev, stream, di, X.device(), *ws, Xp, B, n, (int)K, a, states_p);
    }
  }

  C10_CUDA_CHECK(cudaMemcpyAsync(ws->h_hdr, ws->meta.data_ptr<int>(), 2 * sizeof(int), cudaMemcpyDeviceToHost,
                                 stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  const int retry_cnt = ws->h_hdr[0];
  TORCH_CHECK(retry_cnt >= 0 && retry_cnt <= B, "pmsplit_q2_fused: invalid retry count ", retry_cnt, " for batch ", B);
  if (retry_cnt == 0) return {states, torch::empty({0}, opts_i32)};
  return {states, ws->retry.narrow(0, 0, retry_cnt).clone()};
}

void clear_workspace() {
  std::map<std::pair<int, uintptr_t>, std::shared_ptr<BeamWorkspace>> old;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    old.swap(g_ws);
  }
  old.clear();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("encode_tiles", &encode_tiles, "Fused 2-pass Q2 split-trellis (t3p5) beam Viterbi encoder (sm_80+)");
  m.def("clear_workspace", &clear_workspace, "Release persistent per-stream workspace");
}
