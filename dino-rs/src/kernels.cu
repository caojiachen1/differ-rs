// Only device kernels live here. Rust owns memory, shapes, GEMMs and graph capture.
#include <cuda_fp16.h>
#include <cuda_pipeline.h>
constexpr int H = 384;

extern "C" __global__ void search_transpose(const float *src, float *dst,
                                            int n, int offset, int count) {
    __shared__ float tile[32][33];
    int x = threadIdx.x % 32, y = threadIdx.x / 32;
    int col = blockIdx.x * 32, row = blockIdx.y * 32;
    for (int j = y; j < 32; j += 8)
        if (row + j < count)
            tile[j][x] = src[(row + j) * H + col + x];
    __syncthreads();
    if (row + x < count)
        for (int j = y; j < 32; j += 8)
            dst[(col + j) * n + offset + row + x] = tile[x][j];
}

extern "C" __global__ void search_score(const float *__restrict__ columns,
                                         const float *__restrict__ query,
                                         float *scores, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float sum = 0;
    #pragma unroll 32
    for (int k = 0; k < H; ++k) {
        // Preserve Rust's separate FP32 multiply and add even under fast math.
        float product;
        asm("mul.rn.f32 %0, %1, %2;" : "=f"(product) : "f"(columns[k*n+i]), "f"(query[k]));
        asm("add.rn.f32 %0, %1, %2;" : "=f"(sum) : "f"(sum), "f"(product));
    }
    scores[i] = sum;
}
using U = unsigned;
__device__ __forceinline__ U pair(float x, float y) {
    U u;
    asm("cvt.rn.f16x2.f32 %0,%1,%2;" : "=r"(u) : "f"(y), "f"(x));
    return u;
}

// Each thread produces one RGB pixel in the patch projection's CHW order.
extern "C" __global__ void patchify(const uchar3 *rgb, const half *lut, half *patch, int side) {
    int p = blockIdx.x, g = side / 16;
    int x = (p % g) * 16 + (threadIdx.x % 16),
        y = (p / (g * g)) * side + ((p / g) % g) * 16 + threadIdx.x / 16;
    uchar3 c = rgb[y * side + x];
    int j = 3 * 256 * p + threadIdx.x;
    patch[j] = lut[c.x];
    patch[j + 256] = lut[256 + c.y];
    patch[j + 512] = lut[512 + c.z];
}

extern "C" __global__ void assemble(const uint4 *patch, const uint4 *prefix, uint4 *tokens, int s) {
    int t = blockIdx.x, i = threadIdx.x;
    int b = t / s, j = t % s;
    tokens[t * 48 + i] = j < 5 ? prefix[j * 48 + i] : patch[(t - 5 * (b + 1)) * 48 + i];
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int d = 16; d; d >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}
// Each warp handles one 384-element row, with 12 values per lane.
extern "C" __global__ void normalize_rows(const half2 *src, half2 *dst, int rows) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows)
        return;
    int i = row * 192 + threadIdx.x % 32;
    float2 v[6];
    float a = 0, b = 0;
#pragma unroll
    for (int j = 0; j < 6; j++) {
        float2 t = v[j] = __half22float2(src[i + 32 * j]);
        a += t.x + t.y;
        b += t.x * t.x + t.y * t.y;
    }
    a = warp_sum(a) / H;
    float inv = rsqrtf(fmaxf(warp_sum(b) / H - a * a, 0.f) + 1.e-5f);
#pragma unroll
    for (int j = 0; j < 6; j++)
        dst[i + 32 * j] = __floats2half2_rn((v[j].x - a) * inv, (v[j].y - a) * inv);
}

// Rotary table is generated once in Rust. Split heads and rotate Q/K in one pass.
extern "C" __global__ void rope(const half *x, const float2 *table, half *y, int s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = i / 192, h = (i / 32) % 6, d = i % 32;
    int b = t / s, p = t % s;
    int in = t * 1152 + h * 64 + d, out = ((b * 6 + h) * 3 * s + p) * 64 + d;
    float2 r = table[p * 32 + d];
#pragma unroll
    for (int j = 0; j < 2; j++) {
        float a = x[in + j * H], c = x[in + j * H + 32];
        y[out + j * s * 64] = __float2half_rn(a * r.x - c * r.y);
        y[out + j * s * 64 + 32] = __float2half_rn(c * r.x + a * r.y);
    }
    y[out + 128 * s] = x[in + 2 * H];
    y[out + 128 * s + 32] = x[in + 2 * H + 32];
}

__device__ __forceinline__ void mma(float *acc, uint4 a, U b0, U b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
template <bool transpose> __device__ __forceinline__ uint4 load_matrix(const half *ptr) {
    U addr = __cvta_generic_to_shared(ptr);
    uint4 x;
    if (transpose)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
                     : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
                     : "r"(addr));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                     : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
                     : "r"(addr));
    return x;
}

template <int N> struct Tile {
    static constexpr int value = N;
};
// 64 query rows per CTA. The last layer only needs the CLS query.
// Scores are reduced online, never stored in device memory.
extern "C" __global__ void attention(const half *packed, half *out, int s, int last) {
    constexpr int stride = 72;
    __shared__ __align__(16) half kv[2 * 64 * stride];
    int lane = threadIdx.x % 32, r = lane / 4, c = lane % 4;
    int head = blockIdx.y, batch = head / 6;
    const half *base = packed + head * 3 * s * 64;
    int q = blockIdx.x * 64 + (threadIdx.x / 32) * 16;
    uint4 query[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const U *p = (const U *)base + min(s - 1, q + r) * 32 + i * 8 + c;
        const U *z = (const U *)base + min(s - 1, q + r + 8) * 32 + i * 8 + c;
        query[i] = make_uint4(p[0], z[0], p[4], z[4]);
    }
    float acc[8][4] = {};
    float maximum[2] = {-1.e30f, -1.e30f}, denom[2] = {};
    // All supported token counts have 5 or 9 trailing keys after
    // complete tiles. Use a single MMA group for this short final tile.
    auto step = [&](auto tile, int k) {
        constexpr int width = decltype(tile)::value;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < width / 16; j++) {
            int a = threadIdx.x + 128 * j;
            int row = (a / 8), col = (a % 8) * 8;
            const half *src = base + (s + (width == 64 ? k + row : min(k + row, s - 1))) * 64 + col;
            __pipeline_memcpy_async(kv + row * stride + col, src, 16);
            __pipeline_memcpy_async(kv + (64 + row) * stride + col, src + s * 64, 16);
        }
        __pipeline_commit();
        __pipeline_wait_prior(0);
        __syncthreads();
        if (q >= s || (last && q > 0))
            return;
        float scores[width / 8][4] = {};
#pragma unroll
        for (int d = 0; d < 4; d++) {
#pragma unroll
            for (int j = 0; j < width / 16; j++) {
                uint4 key =
                    load_matrix<false>(kv + (j * 16 + lane % 16) * stride + d * 16 + (lane / 16) * 8);
                mma(scores[2 * j], query[d], key.x, key.z);
                mma(scores[2 * j + 1], query[d], key.y, key.w);
            }
        }
#pragma unroll
        for (int row = 0; row < 2; row++) {
            float mx = maximum[row];
#pragma unroll
            for (int j = 0; j < width / 8; j++) {
#pragma unroll
                for (int v = 0; v < 2; v++) {
                    float &f = scores[j][2 * row + v];
                    f = width == 64 || k + j * 8 + 2 * c + v < s ? f * (1.44269504f / 8.f) : -1.e30f;
                    mx = fmaxf(mx, f);
                }
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
            float scale = exp2f(maximum[row] - mx);
            maximum[row] = mx;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                acc[j][2 * row] *= scale;
                acc[j][2 * row + 1] *= scale;
            }
            float sum = 0;
#pragma unroll
            for (int j = 0; j < width / 8; j++) {
#pragma unroll
                for (int v = 0; v < 2; v++) {
                    float &f = scores[j][2 * row + v];
                    f = exp2f(f - mx);
                    sum += f;
                }
            }
            denom[row] = denom[row] * scale + sum;
        }
#pragma unroll
        for (int j = 0; j < width / 16; j++) {
            float *p = scores[2 * j], *z = scores[2 * j + 1];
            uint4 prob =
                make_uint4(pair(p[0], p[1]), pair(p[2], p[3]), pair(z[0], z[1]), pair(z[2], z[3]));
#pragma unroll
            for (int d = 0; d < 4; d++) {
                uint4 val = load_matrix<true>(kv + (64 + j * 16 + lane % 16) * stride + d * 16 +
                                              (lane / 16) * 8);
                mma(acc[2 * d], prob, val.x, val.y);
                mma(acc[2 * d + 1], prob, val.z, val.w);
            }
        }
    };
    int k = 0;
    for (; k + 64 <= s; k += 64)
        step(Tile<64>{}, k);
    step(Tile<16>{}, k);
#pragma unroll
    for (int row = 0; row < 2; row++) {
        float sum = denom[row];
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        sum += __shfl_xor_sync(0xffffffff, sum, 2);
        int pos = q + r + row * 8;
        if (pos < (last ? 1 : s)) {
            U *dest = (U *)out + ((last ? batch : batch * s + pos) * 192 + (head % 6) * 32 + c);
#pragma unroll
            for (int d = 0; d < 8; d++)
                dest[d * 4] = pair(acc[d][2 * row] / sum, acc[d][2 * row + 1] / sum);
        }
    }
}

extern "C" __global__ void gather(const uint4 *x, uint4 *cls, int s) {
    cls[blockIdx.x * 48 + threadIdx.x] = x[blockIdx.x * s * 48 + threadIdx.x];
}
extern "C" __global__ void finish(const half *x, const float *w, const float *b, float *out) {
    __shared__ float sums[12], squares[12];
    int i = threadIdx.x, t = blockIdx.x * 384 + i;
    float v = x[t], a = warp_sum(v), d = warp_sum(v * v);
    if (i % 32 == 0) {
        sums[i / 32] = a;
        squares[i / 32] = d;
    }
    __syncthreads();
    float mean = warp_sum(i % 32 < 12 ? sums[i % 32] : 0.f) / 384;
    float var = warp_sum(i % 32 < 12 ? squares[i % 32] : 0.f) / 384 - mean * mean;
    out[t] = (v - mean) * rsqrtf(fmaxf(var, 0.f) + 1.e-5f) * w[i] + b[i];
}

// Separable Lanczos3, adaptive support, renormalized edges, 8-bit intermediate.
// Width and height are bounded by 12288; even at side 224 a filter fits 384 taps.
__device__ __forceinline__ float lanczos_weight(float x) {
    if (fabsf(x) < 1e-5f) return 1.f;
    if (fabsf(x) >= 3.f) return 0.f;
    return sinpif(x) * sinpif(x / 3.f) * (0.3039635509270133f / (x*x));
}
__device__ __forceinline__ unsigned char sample_byte(float v) {
    return (unsigned char)min(255, max(0, __float2int_rd(v + 0.5f)));
}
extern "C" __global__ void resize_vertical(const unsigned char *src, unsigned char *temp,
                                           int width, int height, int side) {

    int y=blockIdx.x, i=threadIdx.x, stride=width*3;
    float scale=float(height)/side, support=fmaxf(1.f,scale), center=(y+.5f)*scale;
    int first=max(0,int(floorf(center-3*support)));
    int end=min(height,int(ceilf(center+3*support)));
    __shared__ float weights[384];
    for(int k=i;k<end-first;k+=blockDim.x) weights[k]=lanczos_weight((k+first+.5f-center)/support);
    __syncthreads();
    float sum=0.f;
    for(int k=0;k<end-first;k++) sum+=weights[k];
    for(int x=i;x<stride;x+=blockDim.x) {
        float v=0.f;
        for(int k=0;k<end-first;k++)
            v+=weights[k]*src[(first+k)*stride+x];
        temp[y*stride+x]=sample_byte(v/sum);
    }
}
extern "C" __global__ void resize_horizontal(const unsigned char *temp, uchar3 *dst,
                                             int width, int height, int side) {

    int x=blockIdx.x;
    float scale=float(width)/side, support=fmaxf(1.f,scale), center=(x+.5f)*scale;
    int first=max(0,int(floorf(center-3*support)));
    int end=min(width,int(ceilf(center+3*support)));
    __shared__ float weights[384];
    for(int k=threadIdx.x;k<end-first;k+=blockDim.x)
        weights[k]=lanczos_weight((k+first+.5f-center)/support);
    __syncthreads();
    for(int y=threadIdx.x;y<side;y+=blockDim.x) {
        float sum=0.f,r=0.f,g=0.f,b=0.f;
        const unsigned char *row=temp+3*(y*width+first);
        for(int k=0;k<end-first;k++) {
            float w=weights[k];
            sum+=w;
            r+=w*row[3*k];
            g+=w*row[3*k+1];
            b+=w*row[3*k+2];
        }
        dst[y*side+x]=make_uchar3(sample_byte(r/sum),sample_byte(g/sum),sample_byte(b/sum));
    }
}
