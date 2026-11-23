// build_qwen3_next_80b_mtp_sidecar.cpp
// Native C++17 GGUF v3 sidecar builder for Qwen3-Next-80B-A3B's NextN MTP block (blk.48).
// Uses 12 physical cores (CPU 0..11, 1x 256-bit AVX unit per physical core on Xeon E5-2697 v2).

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

struct SafeTensorSlice {
    uint64_t begin = 0;
    uint64_t end = 0;
};

// Minimal fast parser for safetensors header entries:
// "tensor_name":{"dtype":"BF16","shape":[...],"data_offsets":[begin,end]}
std::unordered_map<std::string, SafeTensorSlice> parse_safetensors_header(const char* json, size_t len) {
    std::unordered_map<std::string, SafeTensorSlice> map;
    size_t pos = 0;
    while (pos < len) {
        size_t q1 = std::string_view(json, len).find('"', pos);
        if (q1 == std::string_view::npos) break;
        size_t q2 = std::string_view(json, len).find('"', q1 + 1);
        if (q2 == std::string_view::npos) break;
        std::string key(json + q1 + 1, q2 - q1 - 1);
        pos = q2 + 1;
        while (pos < len && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) ++pos;
        if (pos >= len || json[pos] != ':') continue;
        ++pos;
        while (pos < len && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) ++pos;
        if (pos >= len || json[pos] != '{') continue;
        int depth = 1;
        size_t obj_start = pos + 1;
        ++pos;
        while (pos < len && depth > 0) {
            if (json[pos] == '{') ++depth;
            else if (json[pos] == '}') --depth;
            ++pos;
        }
        if (key == "__metadata__") continue;
        std::string_view obj(json + obj_start, pos - obj_start - 1);
        size_t doff = obj.find("\"data_offsets\"");
        if (doff == std::string_view::npos) continue;
        size_t lb = obj.find('[', doff);
        size_t comma = obj.find(',', lb);
        size_t rb = obj.find(']', comma);
        if (lb == std::string_view::npos || comma == std::string_view::npos || rb == std::string_view::npos) continue;
        uint64_t b = std::strtoull(std::string(obj.substr(lb + 1, comma - lb - 1)).c_str(), nullptr, 10);
        uint64_t e = std::strtoull(std::string(obj.substr(comma + 1, rb - comma - 1)).c_str(), nullptr, 10);
        map[key] = SafeTensorSlice{b, e};
    }
    return map;
}

inline void bf16_to_f32_row(const uint16_t* src, float* dst, size_t n, float add_bias = 0.0f) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t u32 = ((uint32_t)src[i]) << 16;
        float val;
        std::memcpy(&val, &u32, sizeof(float));
        dst[i] = val + add_bias;
    }
}

void pin_to_physical_core(int core_id) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id % 12, &cpuset); // Xeon E5-2697 v2: 12 physical cores (CPU 0..11)
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
}

struct OutTensor {
    std::string name;
    std::vector<uint64_t> dims;
    ggml_type type;
    std::vector<uint8_t> data;
    uint64_t offset = 0;
};

void write_u32(FILE* f, uint32_t v) { std::fwrite(&v, sizeof(v), 1, f); }
void write_u64(FILE* f, uint64_t v) { std::fwrite(&v, sizeof(v), 1, f); }
void write_str(FILE* f, const std::string& s) {
    uint64_t n = s.size();
    write_u64(f, n);
    std::fwrite(s.data(), 1, n, f);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <model-00041-of-00041.safetensors> <out_mtp_blk48.gguf>\n", argv[0]);
        return 1;
    }
    const char* in_path = argv[1];
    const char* out_path = argv[2];
    auto t0 = std::chrono::steady_clock::now();

    int fd = ::open(in_path, O_RDONLY);
    if (fd < 0) {
        std::perror("open input safetensors");
        return 1;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        std::perror("fstat");
        return 1;
    }
    const size_t file_size = (size_t)st.st_size;
    const uint8_t* base = (const uint8_t*)::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        std::perror("mmap");
        return 1;
    }

    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, base, sizeof(uint64_t));
    const uint8_t* data_base = base + 8 + hdr_len;
    auto slices = parse_safetensors_header((const char*)(base + 8), (size_t)hdr_len);
    std::fprintf(stderr, "[mtp-builder] Parsed %zu tensor slices from %s (%.2f GiB)\n",
                 slices.size(), in_path, (double)file_size / (1024.0 * 1024.0 * 1024.0));

    auto get_bf16 = [&](const std::string& key, size_t expected_elems) -> const uint16_t* {
        auto it = slices.find(key);
        if (it == slices.end()) {
            throw std::runtime_error("Missing tensor in safetensors: " + key);
        }
        size_t bytes = (size_t)(it->second.end - it->second.begin);
        if (bytes != expected_elems * sizeof(uint16_t)) {
            throw std::runtime_error("Size mismatch for " + key + ": got " + std::to_string(bytes) +
                                     " bytes, expected " + std::to_string(expected_elems * 2));
        }
        return (const uint16_t*)(data_base + it->second.begin);
    };

    std::vector<OutTensor> tensors;
    tensors.reserve(20);

    auto add_1d_f32 = [&](const std::string& gguf_name, const std::string& hf_name, uint64_t n, float bias) {
        const uint16_t* src = get_bf16(hf_name, n);
        OutTensor t;
        t.name = gguf_name;
        t.dims = {n};
        t.type = GGML_TYPE_F32;
        t.data.resize(n * sizeof(float));
        bf16_to_f32_row(src, (float*)t.data.data(), n, bias);
        tensors.push_back(std::move(t));
    };

    auto add_2d = [&](const std::string& gguf_name, const std::string& hf_name,
                      uint64_t n_in, uint64_t n_out, ggml_type qtype) {
        const uint16_t* src = get_bf16(hf_name, n_in * n_out);
        OutTensor t;
        t.name = gguf_name;
        t.dims = {n_in, n_out};
        t.type = qtype;
        if (qtype == GGML_TYPE_F32) {
            t.data.resize(n_in * n_out * sizeof(float));
            bf16_to_f32_row(src, (float*)t.data.data(), n_in * n_out, 0.0f);
        } else {
            const size_t row_bytes = ggml_row_size(qtype, (int64_t)n_in);
            t.data.resize(row_bytes * n_out);
            std::vector<float> f32(n_in * n_out);
            bf16_to_f32_row(src, f32.data(), n_in * n_out, 0.0f);
            ggml_quantize_chunk(qtype, f32.data(), t.data.data(), 0, (int64_t)n_out, (int64_t)n_in, nullptr);
        }
        tensors.push_back(std::move(t));
    };

    // 12 physical cores on Xeon E5-2697 v2 for parallel 512-expert quantization
    auto add_3d_experts = [&](const std::string& gguf_name, const char* proj_name,
                              uint64_t n_in, uint64_t n_out, uint64_t n_exp, ggml_type qtype) {
        const size_t row_bytes = ggml_row_size(qtype, (int64_t)n_in);
        const size_t exp_bytes = row_bytes * n_out;
        OutTensor t;
        t.name = gguf_name;
        t.dims = {n_in, n_out, n_exp};
        t.type = qtype;
        t.data.resize(exp_bytes * n_exp);

        std::vector<const uint16_t*> exp_srcs(n_exp);
        for (uint64_t e = 0; e < n_exp; ++e) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "mtp.layers.0.mlp.experts.%llu.%s.weight",
                          (unsigned long long)e, proj_name);
            exp_srcs[e] = get_bf16(buf, n_in * n_out);
        }

        constexpr int kPhysThreads = 12;
        std::atomic<uint64_t> next_e{0};
        std::vector<std::thread> pool;
        pool.reserve(kPhysThreads);
        for (int tid = 0; tid < kPhysThreads; ++tid) {
            pool.emplace_back([&, tid]() {
                pin_to_physical_core(tid);
                std::vector<float> f32(n_in * n_out);
                while (true) {
                    uint64_t e = next_e.fetch_add(1, std::memory_order_relaxed);
                    if (e >= n_exp) break;
                    bf16_to_f32_row(exp_srcs[e], f32.data(), n_in * n_out, 0.0f);
                    ggml_quantize_chunk(qtype, f32.data(), t.data.data() + e * exp_bytes,
                                        0, (int64_t)n_out, (int64_t)n_in, nullptr);
                }
            });
        }
        for (auto& th : pool) th.join();
        tensors.push_back(std::move(t));
    };

    std::fprintf(stderr, "[mtp-builder] Converting dense & norm tensors for blk.48...\n");
    // Norms (+1.0f for Qwen3NextRMSNorm)
    add_1d_f32("blk.48.attn_norm.weight", "mtp.layers.0.input_layernorm.weight", 2048, 1.0f);
    add_1d_f32("blk.48.post_attention_norm.weight", "mtp.layers.0.post_attention_layernorm.weight", 2048, 1.0f);
    add_1d_f32("blk.48.attn_q_norm.weight", "mtp.layers.0.self_attn.q_norm.weight", 256, 1.0f);
    add_1d_f32("blk.48.attn_k_norm.weight", "mtp.layers.0.self_attn.k_norm.weight", 256, 1.0f);
    add_1d_f32("blk.48.nextn.enorm.weight", "mtp.pre_fc_norm_embedding.weight", 2048, 1.0f);
    add_1d_f32("blk.48.nextn.hnorm.weight", "mtp.pre_fc_norm_hidden.weight", 2048, 1.0f);
    add_1d_f32("blk.48.nextn.shared_head_norm.weight", "mtp.norm.weight", 2048, 1.0f);

    // NextN eh_proj & Attention projections
    add_2d("blk.48.nextn.eh_proj.weight", "mtp.fc.weight", 4096, 2048, GGML_TYPE_Q8_0);
    add_2d("blk.48.attn_q.weight", "mtp.layers.0.self_attn.q_proj.weight", 2048, 8192, GGML_TYPE_Q4_K);
    add_2d("blk.48.attn_k.weight", "mtp.layers.0.self_attn.k_proj.weight", 2048, 512, GGML_TYPE_Q4_K);
    add_2d("blk.48.attn_v.weight", "mtp.layers.0.self_attn.v_proj.weight", 2048, 512, GGML_TYPE_Q6_K);
    add_2d("blk.48.attn_output.weight", "mtp.layers.0.self_attn.o_proj.weight", 4096, 2048, GGML_TYPE_Q4_K);

    // Router & Shared expert
    add_2d("blk.48.ffn_gate_inp.weight", "mtp.layers.0.mlp.gate.weight", 2048, 512, GGML_TYPE_F32);
    add_1d_f32("blk.48.ffn_gate_inp_shexp.weight", "mtp.layers.0.mlp.shared_expert_gate.weight", 2048, 0.0f);
    add_2d("blk.48.ffn_gate_shexp.weight", "mtp.layers.0.mlp.shared_expert.gate_proj.weight", 2048, 512, GGML_TYPE_Q5_K);
    add_2d("blk.48.ffn_up_shexp.weight", "mtp.layers.0.mlp.shared_expert.up_proj.weight", 2048, 512, GGML_TYPE_Q5_K);
    add_2d("blk.48.ffn_down_shexp.weight", "mtp.layers.0.mlp.shared_expert.down_proj.weight", 512, 2048, GGML_TYPE_Q6_K);

    // 512 Routed experts (matching blk.0..47 Q4_K / Q6_K types so slot_bytes is identical across all 49 layers!)
    std::fprintf(stderr, "[mtp-builder] Quantizing 512 routed experts (gate_proj -> Q4_K) on 12 physical AVX cores...\n");
    add_3d_experts("blk.48.ffn_gate_exps.weight", "gate_proj", 2048, 512, 512, GGML_TYPE_Q4_K);
    std::fprintf(stderr, "[mtp-builder] Quantizing 512 routed experts (up_proj -> Q4_K) on 12 physical AVX cores...\n");
    add_3d_experts("blk.48.ffn_up_exps.weight", "up_proj", 2048, 512, 512, GGML_TYPE_Q4_K);
    std::fprintf(stderr, "[mtp-builder] Quantizing 512 routed experts (down_proj -> Q6_K) on 12 physical AVX cores...\n");
    add_3d_experts("blk.48.ffn_down_exps.weight", "down_proj", 512, 2048, 512, GGML_TYPE_Q6_K);

    ::munmap((void*)base, file_size);
    ::close(fd);

    // Compute 32-byte aligned offsets
    uint64_t cur_off = 0;
    for (auto& t : tensors) {
        t.offset = cur_off;
        cur_off = (cur_off + t.data.size() + 31) & ~uint64_t(31);
    }

    FILE* out = std::fopen(out_path, "wb");
    if (!out) {
        std::perror("fopen output gguf");
        return 1;
    }

    // GGUF v3 header
    std::fwrite("GGUF", 1, 4, out);
    write_u32(out, 3); // version 3
    write_u64(out, (uint64_t)tensors.size());
    write_u64(out, 3); // 3 metadata KV pairs

    // KV 1: general.architecture = "qwen3next"
    write_str(out, "general.architecture");
    write_u32(out, 8); // GGUF_TYPE_STRING
    write_str(out, "qwen3next");

    // KV 2: general.name = "Qwen3-Next-80B-A3B-Instruct-MTP-blk48"
    write_str(out, "general.name");
    write_u32(out, 8);
    write_str(out, "Qwen3-Next-80B-A3B-Instruct-MTP-blk48");

    // KV 3: qwen3next.nextn_predict_layers = 1
    write_str(out, "qwen3next.nextn_predict_layers");
    write_u32(out, 4); // GGUF_TYPE_UINT32
    write_u32(out, 1);

    // Tensor info directory
    for (const auto& t : tensors) {
        write_str(out, t.name);
        write_u32(out, (uint32_t)t.dims.size());
        for (uint64_t d : t.dims) write_u64(out, d);
        write_u32(out, (uint32_t)t.type);
        write_u64(out, t.offset);
    }

    // Pad to 32-byte alignment for data_start
    long pos = std::ftell(out);
    long aligned = (pos + 31) & ~31L;
    std::vector<uint8_t> zeros(32, 0);
    if (aligned > pos) std::fwrite(zeros.data(), 1, (size_t)(aligned - pos), out);

    // Write tensor payloads with 32-byte alignment
    for (const auto& t : tensors) {
        std::fwrite(t.data.data(), 1, t.data.size(), out);
        size_t rem = ((t.data.size() + 31) & ~size_t(31)) - t.data.size();
        if (rem > 0) std::fwrite(zeros.data(), 1, rem, out);
    }
    std::fclose(out);

    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    std::fprintf(stderr, "[mtp-builder] Wrote %zu tensors (%.2f GiB) to %s in %.2f s\n",
                 tensors.size(), (double)cur_off / (1024.0 * 1024.0 * 1024.0), out_path, sec);
    return 0;
}
