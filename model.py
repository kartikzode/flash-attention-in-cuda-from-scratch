"""
Flash Attention in CUDA from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - vector_add
__global__ void vector_add(const float* a, const float* b, float* c, int n) {
    int i  = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

# Step 2 - scale_array
__global__ void scale_array(float* a, float scalar, int n) {
    // TODO: multiply each element of a by scalar in place
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i] *= scalar;
    }
}

# Step 3 - elementwise_exp
__global__ void elementwise_exp(float* a, int n) {
    // TODO: replace each a[i] with expf(a[i])
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i] = expf(a[i]);
    }
}

# Step 4 - row_max
__global__ void row_max(const float* matrix, float* out, int rows, int cols) {
    // TODO: compute the max of each row and write it to out[r].
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    float max = -INFINITY;
    if (r < rows) {
        for(int c = 0; c < cols; c++){
            max = fmaxf(max, matrix[r*cols + c]);
        }
        out[r] = max;
    }
}

# Step 5 - row_sum
__global__ void row_sum(const float* matrix, float* out, int rows, int cols) {
    // TODO: write out[r] = sum of matrix row r
    extern __shared__ float sdata[];

    int r = blockIdx.x;
    int tid = threadIdx.x;
    
    if (r < rows) {
        // Coalesced loads
        float sum_val = 0.0f;
        for (int c=tid; c < cols; c+= blockDim.x) {
            sum_val += matrix[r*cols + c];
        }

        // Store local results in the shared memory
        sdata[tid] = sum_val;
        __syncthreads();

        // tree based reduction in shared memory
        for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
            if (tid < stride) {
                sdata[tid] += sdata[tid + stride];
            }
            __syncthreads();
        }
        if (tid == 0) {
            out[r] = sdata[0];
        }

    }
}

# Step 6 - dot_product
__device__ float dot_product(const float* a, const float* b, int n) {
    // TODO: return the dot product of a and b
    float val0 = 0.0f;
    float val1 = 0.0f;
    float val2 = 0.0f;
    float val3 = 0.0f;
    int i = 0;

    // 16-byte alignment check
    bool aligned = ((reinterpret_cast<unsigned long long>(a) & 15) == 0) &&
                   ((reinterpret_cast<unsigned long long>(b) & 15) == 0);

    if (aligned) {
        const float4* a4 = reinterpret_cast<const float4*>(a);
        const float4* b4 = reinterpret_cast<const float4*>(b);
        int vec_n = n/4;
        
        #pragma unroll 4
        for (int j = 0; j < vec_n; j++) {
            float4 va = a4[j];
            float4 vb = b4[j];

            // 4 independent FMA chains to hide pipeline latency
            val0 = fmaf(va.x, vb.x, val0);
            val1 = fmaf(va.y, vb.y, val1);
            val2 = fmaf(va.z, vb.z, val2);
            val3 = fmaf(va.w, vb.w, val3);
        }
        i = vec_n * 4;
    }

    // combining the 4 partial accumulators
    float val = (val0 + val1) + (val2 + val3);

    // Scalar cleanup for remaining elements (or unligned inputs)
    for (; i < n; i++) {
        val = fmaf(a[i], b[i], val);
    }

    return val;
}

# Step 7 - matmul
__global__ void matmul(const float* a, const float* b, float* c, int m, int k, int n) {
    // TODO: compute C = A * B for row-major matrices

    constexpr int MAX_TILE = 16;
    __shared__ float Ads [MAX_TILE] [MAX_TILE];
    __shared__ float Bds [MAX_TILE] [MAX_TILE];

    int bx = blockIdx.x ; int by = blockIdx.y;
    int tx = threadIdx.x; int ty = threadIdx.y;
    int tile_w = blockDim.x; int tile_h = blockDim.y;

    // Get the row and column value of the C matrix to work on
    int row = by * tile_h + ty;
    int col = bx * tile_w + tx;

    // Loop over the A and B tiles required to compute C elements
    float value = 0.0f;
    int num_tiles = (k + tile_w - 1) / tile_w;
    for(int ph = 0; ph < num_tiles; ++ph) {
        
        // Collaborative loading of A and B tiles into Shares Memory
        int a_col = ph * tile_w + tx;
        if (row < m && a_col < k) {
            Ads[ty][tx] = a[row*k + a_col];
        } else {
            Ads[ty][tx] = 0.0f;
        }

        int b_row = ph * tile_h + ty;
        if (b_row < k && col < n) {
            Bds[ty][tx] = b[b_row*n + col];
        } else {
            Bds[ty][tx] = 0.0f;
        }

        // Wait until all threads in the block have loaded their elements
        __syncthreads();

        // 3. Multiply the two tiles together
        for (int i = 0; i < tile_w; ++i) {
            value += Ads[ty][i] * Bds[i][tx];
        }

        // Wait before the next iteration overwrites Ads and Bds
        __syncthreads();
    }

    if (row < m && col < n) {
        c[row * n + col] = value;
    }
}

# Step 8 - transpose
__global__ void transpose(const float* in, float* out, int rows, int cols) {
    // TODO: write out[c*rows + r] = in[r*cols + c]
    
    constexpr int TILE = 16;
    __shared__ float tile [TILE][TILE + 1];

    int bx = blockIdx.x ; int by = blockIdx.y;
    int tx = threadIdx.x; int ty = threadIdx.y;
    int tile_w = blockDim.x; int tile_h = blockDim.y;

    // Get the row and column value of the in matrix to transpose
    int row = by * tile_h + ty;
    int col = bx * tile_w + tx;

    // Coalesced loads from VRAM to Shared mem
    if (row < rows && col < cols) {

        tile[ty][tx] = in[row*cols + col];

    } else {
        tile[ty][tx] = 0.0f;
    }

    __syncthreads();

    // transposed offsets
    int out_col = by*tile_h + tx;
    int out_row = bx*tile_w + ty;

    // Write to out matrix

    if (out_row < cols && out_col < rows) {
            out[out_row*rows + out_col] = tile[tx][ty];
    }

}

# Step 9 - qk_scores
__global__ void qk_scores(const float* q, const float* k, float* scores, int seq_len, int head_dim) {
    // TODO: compute scores[i, j] = dot(q_row_i, k_row_j) / sqrt(head_dim)

    int bx = blockIdx.x ; int by = blockIdx.y;
    int tx= threadIdx.x ; int ty = threadIdx.y;
    int tile_w = blockDim.x ; int tile_h = blockDim.y;

    int row = by*tile_h + ty;
    int col = bx*tile_w + tx;

    if (row < seq_len && col < seq_len) {

        q += row*head_dim;
        k += col*head_dim; 

        float val = 0.0f;
        val = dot_product(q, k, head_dim);
        float scalar = rsqrt(static_cast<float>(head_dim));

        val *= scalar;


        scores[row*seq_len + col] = val;
    }
}

# Step 10 - softmax_rows
__global__ void softmax_rows(float* matrix, int rows, int cols) {
    int r = blockIdx.x;
    int tid = threadIdx.x;

    if (r >= rows) return;

    // 1. Find per-row maximum
    float local_max = -INFINITY;
    for (int c = tid; c < cols; c += blockDim.x) {
        local_max = fmaxf(local_max, matrix[r * cols + c]);
    }

    __shared__ float sdata[128];
    sdata[tid] = local_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            sdata[tid] = fmaxf(sdata[tid], sdata[tid + stride]);
        }
        __syncthreads();
    }

    float row_max = sdata[0];
    __syncthreads(); // Ensure all threads read row_max before sdata is reused

    // 2. Exponentiate (shifted by row_max) and accumulate per-row sum
    float local_sum = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        float val = expf(matrix[r * cols + c] - row_max);
        matrix[r * cols + c] = val;
        local_sum += val;
    }

    sdata[tid] = local_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }

    float row_sum = sdata[0];

    // 3. Normalize each element in place
    for (int c = tid; c < cols; c += blockDim.x) {
        matrix[r * cols + c] /= row_sum;
    }
}

# Step 11 - pv_matmul
__global__ void pv_matmul(const float* p, const float* v, float* out, int seq_len, int head_dim) {
    // TODO: compute out[i, d] = sum_j p[i, j] * v[j, d]
    constexpr int TILE = 16;
    __shared__ float p_tile [TILE][TILE];
    __shared__ float v_tile [TILE][TILE];

    int bx = blockIdx.x ; int by = blockIdx.y;
    int tx= threadIdx.x ; int ty = threadIdx.y;
    int tile_w = blockDim.x ; int tile_h = blockDim.y;

    int row = by*tile_h + ty;
    int col = bx*tile_w + tx;
    int num_tiles = (seq_len + tile_w - 1) / tile_w;
    float val = 0.0f;

    // load tile of P and V
    for (int tileIdx = 0; tileIdx < num_tiles; tileIdx++) {

        int p_col = tileIdx*tile_w + tx;
        if (row < seq_len && p_col < seq_len) {
            p_tile[ty][tx] = p[row*seq_len + p_col];
        } else {
            p_tile[ty][tx] = 0.0f;
        }

        int v_row = tileIdx*tile_w + ty;
        if (v_row < seq_len && col < head_dim) {
            v_tile[ty][tx] = v[v_row*head_dim + col];
        } else {
            v_tile[ty][tx] = 0.0f;
        }
        
        // Wait until all threads in the block have loaded their elements
        __syncthreads();

        // 3. Multiply the two tiles together
        for (int i = 0; i < tile_w; ++i) {
            val += p_tile[ty][i] * v_tile[i][tx];
        }

        // Wait before the next iteration overwrites Ads and Bds
        __syncthreads();
    }

    if (row < seq_len && col < head_dim) {
        out[row * head_dim + col] = val;
    }

}

# Step 12 - naive_attention
void naive_attention(const float* d_q, const float* d_k, const float* d_v, float* d_out, int seq_len, int head_dim) {
    // TODO: allocate scratch, launch qk_scores -> softmax_rows -> pv_matmul, free scratch

    size_t bytes = static_cast<size_t>(seq_len) * seq_len * sizeof(float);
    float* d_scores = nullptr;
    cudaMalloc(&d_scores, bytes);

    int BLOCKSIZE = 16;
    dim3 scores_block(BLOCKSIZE, BLOCKSIZE), scores_grid((seq_len + BLOCKSIZE - 1)/ BLOCKSIZE, (seq_len + BLOCKSIZE - 1)/ BLOCKSIZE);
    qk_scores<<<scores_grid, scores_block>>>(d_q, d_k, d_scores, seq_len, head_dim);

    dim3 softmax_block(128), softmax_grid(seq_len);
    softmax_rows<<<softmax_grid, softmax_block>>>(d_scores, seq_len, seq_len);


    pv_matmul<<<scores_grid, scores_block>>>(d_scores, d_v, d_out, seq_len, head_dim);

    cudaFree(d_scores);
}

# Step 13 - online_max
__device__ float online_max(float old_max, float new_val) {
    // TODO: return the running max of old_max and new_val
    float new_max;
    new_max = fmaxf(old_max, new_val);
    return new_max;
}

# Step 14 - correction_factor
__device__ float correction_factor(float old_max, float new_max) {
    // TODO: return the scalar used to rescale running statistics
    return expf(old_max - new_max);
}

# Step 15 - update_running_sum
__device__ float update_running_sum(float old_sum, float correction, float block_sum) {
    // TODO: combine the rescaled old sum with the new block sum
    return old_sum* correction + block_sum;
}

# Step 16 - rescale_output
__device__ void rescale_output(float* out_row, int head_dim, float correction) {
    // TODO: multiply each of the head_dim entries of out_row by correction in place
    for (int k= 0; k < head_dim; k++) {
        out_row[k] *= correction;
    }
}

# Step 17 - load_tile
__device__ void load_tile(const float* src, float* shared_dst,
                          int src_row_start, int src_col_start,
                          int src_rows, int src_cols,
                          int tile_rows, int tile_cols,
                          int thread_id, int num_threads) {
    // TODO: cooperatively copy the tile into shared_dst, zero-filling out-of-bounds positions.

    int total_elements = tile_rows * tile_cols;
    for (int i= thread_id; i < total_elements; i+= num_threads) {
        int row = i / tile_cols;
        int col = i % tile_cols;

        int src_row = src_row_start + row;
        int src_col = src_col_start + col;

        if (src_row < src_rows && src_col < src_cols) {
            shared_dst[i] = src[src_row* src_cols + src_col];
        } else {
            shared_dst[i] = 0.0f;
        }
    }

    
}

# Step 18 - tile_scores
__device__ void tile_scores(const float* q_tile, const float* k_tile, float* s_tile,
                            int tile_q, int tile_k, int head_dim, float scale,
                            int thread_id, int num_threads) {
    // TODO: cooperatively fill s_tile[i, j] = scale * dot(q_tile[i, :], k_tile[j, :])
    int num_elements = tile_q * tile_k;

    for (int i = thread_id; i < num_elements; i+= num_threads) {
        int row = i / tile_k;
        int col = i % tile_k;

        float val = 0.0f;
        val = dot_product(q_tile + row*head_dim, k_tile + col*head_dim, head_dim);
        val *= scale;

        if (row < tile_q && col < tile_k) {
            s_tile[row*tile_k + col] = val;
        }


    }

}

# Step 19 - tile_rowmax
__device__ void tile_rowmax(const float* s_tile, float* row_max_out, int tile_q, int tile_k, int thread_id, int num_threads) {
    // TODO: write row_max_out[r] = max over c of s_tile[r, c]
    if (num_threads >= 32 && num_threads % 32 == 0) {
        int warp_id = thread_id / 32;
        int lane_id = thread_id % 32;
        int num_warps = num_threads / 32;

        for (int row = warp_id; row < tile_q; row += num_warps) {
            float max_val = -INFINITY;
            for (int c = lane_id; c < tile_k; c += 32) {
                max_val = fmaxf(max_val, s_tile[row * tile_k + c]);
            }
            for (int offset = 16; offset > 0; offset /= 2) {
                max_val = fmaxf(max_val, __shfl_down_sync(0xffffffff, max_val, offset));
            }
            if (lane_id == 0) {
                row_max_out[row] = max_val;
            }
        }
    } else {
        for (int row = thread_id; row < tile_q; row += num_threads) {
            float max_val = -INFINITY;
            for (int c = 0; c < tile_k; ++c) {
                max_val = fmaxf(max_val, s_tile[row * tile_k + c]);
            }
            row_max_out[row] = max_val;
        }
    }
}

# Step 20 - tile_exp
__device__ void tile_exp(float* s_tile, const float* row_max,
                         int tile_q, int tile_k,
                         int thread_id, int num_threads) {
    // TODO: for each (r, c) in the tile, set s_tile[r*tile_k+c] = expf(s_tile[r*tile_k+c] - row_max[r])
    int num_elements = tile_q * tile_k;

    for(int i = thread_id; i < num_elements; i+= num_threads) {
        int row = i / tile_k;
        int col = i % tile_k;

        s_tile[row*tile_k + col] = expf(s_tile[row*tile_k + col] - row_max[row]);
    }
}

# Step 21 - tile_rowsum
__device__ void tile_rowsum(const float* p_tile, float* row_sum_out,
                            int tile_q, int tile_k,
                            int thread_id, int num_threads) {
    // TODO: cooperatively fill row_sum_out[r] with the sum of p_tile row r
if (num_threads >= 32 && num_threads % 32 == 0) {
        int warp_id = thread_id / 32;
        int lane_id = thread_id % 32;
        int num_warps = num_threads / 32;

        for (int row = warp_id; row < tile_q; row += num_warps) {
            float sum = 0.0f;
            for (int c = lane_id; c < tile_k; c += 32) {
                sum += p_tile[row * tile_k + c];
            }
            for (int offset = 16; offset > 0; offset /= 2) {
                sum += __shfl_down_sync(0xffffffff, sum, offset);
            }
            if (lane_id == 0) {
                row_sum_out[row] = sum;
            }
        }
    } 
    else {
        for (int row = thread_id; row < tile_q; row += num_threads) {
            float sum = 0.0f;
            for (int c = 0; c < tile_k; ++c) {
                sum += p_tile[row * tile_k + c];
            }
            row_sum_out[row] = sum;
        }
    }
}

# Step 22 - accumulate_pv
__device__ void accumulate_pv(const float* p_tile, const float* v_tile, float* out_acc, int tile_q, int tile_k, int head_dim, int thread_id, int num_threads) {
    // TODO: cooperatively add P_tile * V_tile into out_acc
    constexpr int TM = 4;
    constexpr int TN = 4;

    bool can_vectorize = (tile_q % TM == 0) &&
                         (head_dim % TN == 0) &&
                         ((reinterpret_cast<unsigned long long>(v_tile) & 15) == 0) &&
                         ((reinterpret_cast<unsigned long long>(out_acc) & 15) == 0);

    if (can_vectorize) {
        int row_tiles = tile_q / TM;
        int col_tiles = head_dim / TN;
        int total_tiles = row_tiles * col_tiles;

        for (int t = thread_id; t < total_tiles; t += num_threads) {
            int row_base = (t / col_tiles) * TM;
            int col_base = (t % col_tiles) * TN;

            float4 acc[TM];
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                acc[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }

            for (int k = 0; k < tile_k; ++k) {
                float4 v_reg = *reinterpret_cast<const float4*>(&v_tile[k * head_dim + col_base]);

                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    float p_val = p_tile[(row_base + i) * tile_k + k];
                    acc[i].x = fmaf(p_val, v_reg.x, acc[i].x);
                    acc[i].y = fmaf(p_val, v_reg.y, acc[i].y);
                    acc[i].z = fmaf(p_val, v_reg.z, acc[i].z);
                    acc[i].w = fmaf(p_val, v_reg.w, acc[i].w);
                }
            }

            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                float4* out_ptr = reinterpret_cast<float4*>(&out_acc[(row_base + i) * head_dim + col_base]);
                float4 prev = *out_ptr;
                prev.x += acc[i].x;
                prev.y += acc[i].y;
                prev.z += acc[i].z;
                prev.w += acc[i].w;
                *out_ptr = prev;
            }
        }
    } else {
        int num_elements = tile_q * head_dim;
        for (int i = thread_id; i < num_elements; i += num_threads) {
            int row = i / head_dim;
            int col = i % head_dim;
            float out = 0.0f;
            for (int k = 0; k < tile_k; ++k) {
                out += p_tile[row * tile_k + k] * v_tile[k * head_dim + col];
            }
            out_acc[row * head_dim + col] += out;
        }
    }
}

# Step 23 - flash_attention_kernel
__global__ void flash_attention_kernel(const float* q, const float* k, const float* v,
                                       float* out, int seq_len, int head_dim,
                                       int tile_q, int tile_k, float scale) {
    extern __shared__ float smem[];
    int offset = 0;

    float* q_tile      = smem + offset; offset += tile_q * head_dim;
    float* k_tile      = smem + offset; offset += tile_k * head_dim;
    float* v_tile      = smem + offset; offset += tile_k * head_dim;
    float* s_tile      = smem + offset; offset += tile_q * tile_k;
    float* out_acc     = smem + offset; offset += tile_q * head_dim;
    float* running_max = smem + offset; offset += tile_q;
    float* running_sum = smem + offset; offset += tile_q;
    float* block_max   = smem + offset; offset += tile_q;
    float* block_sum   = smem + offset; offset += tile_q;

    int thread_id = threadIdx.x;
    int num_threads = blockDim.x;
    int q_start = blockIdx.x * tile_q;
    if (q_start >= seq_len) return;

    for (int i = thread_id; i < tile_q * head_dim; i += num_threads) {
        out_acc[i] = 0.0f;
    }
    for (int i = thread_id; i < tile_q; i += num_threads) {
        running_max[i] = -INFINITY;
        running_sum[i] = 0.0f;
    }
    __syncthreads();

    load_tile(q, q_tile, q_start, 0, seq_len, head_dim, tile_q, head_dim, thread_id, num_threads);
    __syncthreads();

    for (int kv_start = 0; kv_start < seq_len; kv_start += tile_k) {
        load_tile(k, k_tile, kv_start, 0, seq_len, head_dim, tile_k, head_dim, thread_id, num_threads);
        load_tile(v, v_tile, kv_start, 0, seq_len, head_dim, tile_k, head_dim, thread_id, num_threads);
        __syncthreads();

        tile_scores(q_tile, k_tile, s_tile, tile_q, tile_k, head_dim, scale, thread_id, num_threads);
        __syncthreads();

        for (int idx = thread_id; idx < tile_q * tile_k; idx += num_threads) {
            int c = idx % tile_k;
            if (kv_start + c >= seq_len) {
                s_tile[idx] = -INFINITY;
            }
        }
        __syncthreads();

        tile_rowmax(s_tile, block_max, tile_q, tile_k, thread_id, num_threads);
        __syncthreads();

        tile_exp(s_tile, block_max, tile_q, tile_k, thread_id, num_threads);
        __syncthreads();

        tile_rowsum(s_tile, block_sum, tile_q, tile_k, thread_id, num_threads);
        __syncthreads();

        for (int r = thread_id; r < tile_q; r += num_threads) {
            float old_max = running_max[r];
            float new_max = online_max(old_max, block_max[r]);
            float old_corr = correction_factor(old_max, new_max);
            float blk_corr = correction_factor(block_max[r], new_max);

            rescale_output(out_acc + r * head_dim, head_dim, old_corr);
            for (int c = 0; c < tile_k; ++c) {
                s_tile[r * tile_k + c] *= blk_corr;
            }
            running_sum[r] = update_running_sum(running_sum[r], old_corr, block_sum[r] * blk_corr);
            running_max[r] = new_max;
        }
        __syncthreads();

        accumulate_pv(s_tile, v_tile, out_acc, tile_q, tile_k, head_dim, thread_id, num_threads);
        __syncthreads();
    }

    for (int idx = thread_id; idx < tile_q * head_dim; idx += num_threads) {
        int r = idx / head_dim;
        int c = idx % head_dim;
        int global_r = q_start + r;
        if (global_r < seq_len) {
            float inv_sum = (running_sum[r] > 0.0f) ? (1.0f / running_sum[r]) : 0.0f;
            out[global_r * head_dim + c] = out_acc[idx] * inv_sum;
        }
    }
}

# Step 24 - flash_attention_launcher
void flash_attention_launcher(const float* d_q, const float* d_k, const float* d_v,
                              float* d_out, int seq_len, int head_dim,
                              int tile_q, int tile_k) {
    if (seq_len <= 0) return;

    float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    int num_blocks = (seq_len + tile_q - 1) / tile_q;
    int threads_per_block = 128;

    size_t smem_floats = static_cast<size_t>(tile_q) * head_dim +  // q_tile
                         static_cast<size_t>(tile_k) * head_dim +  // k_tile
                         static_cast<size_t>(tile_k) * head_dim +  // v_tile
                         static_cast<size_t>(tile_q) * tile_k +    // s_tile
                         static_cast<size_t>(tile_q) * head_dim +  // out_acc
                         static_cast<size_t>(tile_q) * 4;          // running_max, running_sum, block_max, block_sum

    size_t shared_mem_bytes = smem_floats * sizeof(float);

    flash_attention_kernel<<<num_blocks, threads_per_block, shared_mem_bytes>>>(
        d_q, d_k, d_v, d_out, seq_len, head_dim, tile_q, tile_k, scale
    );
}

# Step 25 - causal_mask
__device__ void causal_mask(float* s_tile, int q_row_start, int k_col_start,
                            int tile_q, int tile_k, int thread_id, int num_threads) {
    int total = tile_q * tile_k;
    for (int idx = thread_id; idx < total; idx += num_threads) {
        int r = idx / tile_k;
        int c = idx % tile_k;
        int global_q = q_row_start + r;
        int global_k = k_col_start + c;
        if (global_k > global_q) {
            s_tile[idx] = -INFINITY;
        }
    }
}

# Step 26 - flash_attention_causal_kernel
__global__ void flash_attention_causal_kernel(const float* q, const float* k, const float* v,
                                              float* out, int seq_len, int head_dim,
                                              int tile_q, int tile_k, float scale) {
    extern __shared__ float smem[];
    int offset = 0;

    float* q_tile      = smem + offset; offset += tile_q * head_dim;
    float* k_tile      = smem + offset; offset += tile_k * head_dim;
    float* v_tile      = smem + offset; offset += tile_k * head_dim;
    float* s_tile      = smem + offset; offset += tile_q * tile_k;
    float* out_acc     = smem + offset; offset += tile_q * head_dim;
    float* running_max = smem + offset; offset += tile_q;
    float* running_sum = smem + offset; offset += tile_q;
    float* block_max   = smem + offset; offset += tile_q;
    float* block_sum   = smem + offset; offset += tile_q;

    int thread_id = threadIdx.x;
    int num_threads = blockDim.x;
    int q_start = blockIdx.x * tile_q;
    if (q_start >= seq_len) return;

    for (int i = thread_id; i < tile_q * head_dim; i += num_threads) {
        out_acc[i] = 0.0f;
    }
    for (int i = thread_id; i < tile_q; i += num_threads) {
        running_max[i] = -INFINITY;
        running_sum[i] = 0.0f;
    }
    __syncthreads();

    load_tile(q, q_tile, q_start, 0, seq_len, head_dim, tile_q, head_dim, thread_id, num_threads);
    __syncthreads();

    for (int kv_start = 0; kv_start < seq_len; kv_start += tile_k) {
        load_tile(k, k_tile, kv_start, 0, seq_len, head_dim, tile_k, head_dim, thread_id, num_threads);
        load_tile(v, v_tile, kv_start, 0, seq_len, head_dim, tile_k, head_dim, thread_id, num_threads);
        __syncthreads();

        tile_scores(q_tile, k_tile, s_tile, tile_q, tile_k, head_dim, scale, thread_id, num_threads);
        __syncthreads();

        // Mask out-of-bounds keys on partial tail K/V tiles
        for (int idx = thread_id; idx < tile_q * tile_k; idx += num_threads) {
            int c = idx % tile_k;
            if (kv_start + c >= seq_len) {
                s_tile[idx] = -INFINITY;
            }
        }
        // Apply causal mask (query q_start + r cannot attend to key kv_start + c > q_start + r)
        causal_mask(s_tile, q_start, kv_start, tile_q, tile_k, thread_id, num_threads);
        __syncthreads();

        tile_rowmax(s_tile, block_max, tile_q, tile_k, thread_id, num_threads);
        __syncthreads();

        tile_exp(s_tile, block_max, tile_q, tile_k, thread_id, num_threads);
        __syncthreads();

        tile_rowsum(s_tile, block_sum, tile_q, tile_k, thread_id, num_threads);
        __syncthreads();

        for (int r = thread_id; r < tile_q; r += num_threads) {
            float old_max = running_max[r];
            float new_max = online_max(old_max, block_max[r]);
            float old_corr = correction_factor(old_max, new_max);
            float blk_corr = correction_factor(block_max[r], new_max);

            rescale_output(out_acc + r * head_dim, head_dim, old_corr);
            for (int c = 0; c < tile_k; ++c) {
                s_tile[r * tile_k + c] *= blk_corr;
            }
            running_sum[r] = update_running_sum(running_sum[r], old_corr, block_sum[r] * blk_corr);
            running_max[r] = new_max;
        }
        __syncthreads();

        accumulate_pv(s_tile, v_tile, out_acc, tile_q, tile_k, head_dim, thread_id, num_threads);
        __syncthreads();
    }

    for (int idx = thread_id; idx < tile_q * head_dim; idx += num_threads) {
        int r = idx / head_dim;
        int c = idx % head_dim;
        int global_r = q_start + r;
        if (global_r < seq_len) {
            float inv_sum = (running_sum[r] > 0.0f) ? (1.0f / running_sum[r]) : 0.0f;
            out[global_r * head_dim + c] = out_acc[idx] * inv_sum;
        }
    }
}

