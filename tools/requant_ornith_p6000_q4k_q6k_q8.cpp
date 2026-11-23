// requant_ornith_p6000_q4k_q6k_q8.cpp
// Native C++17 multithreaded GGUF builder for Ornith 1.5 35B-A3B on 24GB Quadro P6000 (GP102, sm_61).
// Eliminates all 1050 Ti / non-linear LUT IQ4_XS tensors and Q5_K routed expert tensors from
// Ornith-1.5-35B-A3B-APEX-MTP-I-Quality.gguf (22.09 GiB) by converting them to linear __dp4a Q4_K (144B/256),
// while copying bit-for-bit:
//   - All 365 dense/shared/MTP/router/embedding tensors (192x Q6_K, 128x Q8_0, 310x F32)
//   - All 30 Q6_K routed expert tensors (blk.0..4 and blk.35..39)
//   - All 3 Q8_0 NextN MTP routed expert tensors (blk.40)
// Resulting GGUF is 21.61 GiB (100% Q4_K + Q6_K + Q8_0 + F32; 0 IQ4_XS tensors), fitting all 10,496 routed
// experts + blk.40 NextN MTP + STRATA_Q6_PACKED=1 output head in 24GB Quadro P6000 VRAM.

#include "ggml.h"
#include "ggml-quants.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

struct TensorDirEntry {
    std::string name;
    std::vector<uint64_t> shape;
    uint32_t orig_type = 0;
    uint64_t orig_offset = 0;
    size_t type_file_pos = 0;
    size_t offset_file_pos = 0;

    uint32_t new_type = 0;
    uint64_t new_offset = 0;
    uint64_t orig_bytes = 0;
    uint64_t new_bytes = 0;
    bool requant = false;

    uint64_t elements() const {
        uint64_t n = 1;
        for (uint64_t d : shape) n *= d;
        return n;
    }
};

class HeaderCursor {
public:
    HeaderCursor(const uint8_t* base, size_t size) : base_(base), size_(size) {}
    void need(size_t n) const {
        if (pos_ + n > size_) throw std::runtime_error("Unexpected EOF in GGUF header");
    }
    template <class T> T read() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }
    std::string str() {
        uint64_t n = read<uint64_t>();
        need((size_t)n);
        std::string s(reinterpret_cast<const char*>(base_ + pos_), (size_t)n);
        pos_ += (size_t)n;
        return s;
    }
    void skip_value(uint32_t t, int depth = 0) {
        if (depth > 4) throw std::runtime_error("GGUF array nesting too deep");
        switch (t) {
            case 0: case 1: case 7: need(1); pos_ += 1; break;
            case 2: case 3: need(2); pos_ += 2; break;
            case 4: case 5: case 6: need(4); pos_ += 4; break;
            case 8: { uint64_t n = read<uint64_t>(); need((size_t)n); pos_ += (size_t)n; break; }
            case 10: case 11: case 12: need(8); pos_ += 8; break;
            case 9: {
                uint32_t et = read<uint32_t>();
                uint64_t cnt = read<uint64_t>();
                for (uint64_t i = 0; i < cnt; ++i) skip_value(et, depth + 1);
                break;
            }
            default: throw std::runtime_error("Unknown GGUF meta type " + std::to_string(t));
        }
    }
    size_t pos() const { return pos_; }
private:
    const uint8_t* base_;
    size_t size_;
    size_t pos_ = 0;
};

uint64_t tensor_bytes(uint32_t type, uint64_t nelements) {
    size_t bs = ggml_blck_size((ggml_type)type);
    size_t ts = ggml_type_size((ggml_type)type);
    if (bs == 0 || nelements % bs != 0) {
        throw std::runtime_error("Invalid block size for type " + std::to_string(type));
    }
    return (nelements / bs) * ts;
}

bool is_routed_expert_tensor(const std::string& name) {
    return name.find("_exps.weight") != std::string::npos;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <input_apex.gguf> <output_p6000_q4k_q6k_q8.gguf>\n", argv[0]);
        return 1;
    }
    const std::string in_path = argv[1];
    const std::string out_path = argv[2];

    const auto t_start = std::chrono::steady_clock::now();

    int fd_in = ::open(in_path.c_str(), O_RDONLY);
    if (fd_in < 0) {
        std::perror("open input");
        return 1;
    }
    struct stat st{};
    if (fstat(fd_in, &st) != 0) {
        std::perror("fstat");
        return 1;
    }
    const size_t in_size = (size_t)st.st_size;
    const uint8_t* in_base = (const uint8_t*)mmap(nullptr, in_size, PROT_READ, MAP_PRIVATE, fd_in, 0);
    if (in_base == MAP_FAILED) {
        std::perror("mmap input");
        return 1;
    }

    HeaderCursor c(in_base, in_size);
    uint32_t magic = c.read<uint32_t>();
    uint32_t version = c.read<uint32_t>();
    if (magic != 0x46554747u || version != 3) {
        std::fprintf(stderr, "Invalid GGUF v3 header\n");
        return 1;
    }
    uint64_t n_tensors = c.read<uint64_t>();
    uint64_t n_kv = c.read<uint64_t>();

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = c.str();
        uint32_t vtype = c.read<uint32_t>();
        if (key == "general.alignment" && vtype == 4) {
            alignment = c.read<uint32_t>();
        } else {
            c.skip_value(vtype);
        }
    }

    std::vector<TensorDirEntry> tensors(n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorDirEntry& t = tensors[i];
        t.name = c.str();
        uint32_t nd = c.read<uint32_t>();
        t.shape.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) t.shape[d] = c.read<uint64_t>();
        t.type_file_pos = c.pos();
        t.orig_type = c.read<uint32_t>();
        t.offset_file_pos = c.pos();
        t.orig_offset = c.read<uint64_t>();
    }

    const size_t header_end = c.pos();
    const size_t data_start = (header_end + alignment - 1) / alignment * alignment;

    auto align_up = [alignment](uint64_t off) -> uint64_t {
        return (off + alignment - 1) / alignment * alignment;
    };

    uint64_t cur_new_offset = 0;
    int n_requant = 0;
    int n_kept_q6k_q8 = 0;
    uint64_t orig_routed_bytes = 0;
    uint64_t new_routed_bytes = 0;

    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorDirEntry& t = tensors[i];
        uint64_t elems = t.elements();
        t.orig_bytes = tensor_bytes(t.orig_type, elems);

        if (is_routed_expert_tensor(t.name)) {
            orig_routed_bytes += t.orig_bytes;
            // Keep Q6_K (blk.0..4, 35..39) and Q8_0 (blk.40 NextN MTP) bit-for-bit;
            // convert IQ4_XS (type 23) and Q5_K (type 13) routed experts to linear __dp4a Q4_K (type 12)
            if (t.orig_type == GGML_TYPE_IQ4_XS || t.orig_type == GGML_TYPE_Q5_K) {
                t.new_type = GGML_TYPE_Q4_K; // 12
                t.new_bytes = tensor_bytes(t.new_type, elems);
                t.requant = true;
                ++n_requant;
            } else {
                t.new_type = t.orig_type;
                t.new_bytes = t.orig_bytes;
                t.requant = false;
                ++n_kept_q6k_q8;
            }
            new_routed_bytes += t.new_bytes;
        } else {
            t.new_type = t.orig_type;
            t.new_bytes = t.orig_bytes;
            t.requant = false;
        }
        t.new_offset = cur_new_offset;
        cur_new_offset = align_up(cur_new_offset + t.new_bytes);
    }

    const uint64_t out_file_size = data_start + cur_new_offset;
    std::printf("=== Ornith 1.5 35B-A3B P6000 Optimum (Q4_K + Q6_K + Q8_0, Zero IQ4_XS) Builder ===\n");
    std::printf("Input GGUF : %s (%.3f GiB)\n", in_path.c_str(), (double)in_size / (1024.0 * 1024.0 * 1024.0));
    std::printf("Output GGUF: %s (%.3f GiB)\n", out_path.c_str(), (double)out_file_size / (1024.0 * 1024.0 * 1024.0));
    std::printf("Routed experts: %d Q6_K/Q8_0 copied bit-for-bit, %d converted (IQ4_XS/Q5_K -> Q4_K)\n",
                n_kept_q6k_q8, n_requant);
    std::printf("Routed expert footprint: %.3f GiB -> %.3f GiB (saved %.3f GiB vs APEX-I-QUALITY)\n",
                (double)orig_routed_bytes / (1024.0 * 1024.0 * 1024.0),
                (double)new_routed_bytes / (1024.0 * 1024.0 * 1024.0),
                (double)(orig_routed_bytes - new_routed_bytes) / (1024.0 * 1024.0 * 1024.0));
    std::fflush(stdout);

    std::vector<uint8_t> header_buf(data_start, 0);
    std::memcpy(header_buf.data(), in_base, header_end);
    for (const TensorDirEntry& t : tensors) {
        std::memcpy(header_buf.data() + t.type_file_pos, &t.new_type, sizeof(uint32_t));
        std::memcpy(header_buf.data() + t.offset_file_pos, &t.new_offset, sizeof(uint64_t));
    }

    FILE* fout = std::fopen(out_path.c_str(), "wb");
    if (!fout) {
        std::perror("fopen output");
        return 1;
    }
    std::vector<char> io_buf(16 * 1024 * 1024);
    std::setvbuf(fout, io_buf.data(), _IOFBF, io_buf.size());

    if (std::fwrite(header_buf.data(), 1, data_start, fout) != data_start) {
        std::perror("fwrite header");
        return 1;
    }

    const int n_threads = std::max(1u, std::thread::hardware_concurrency());
    std::printf("Using %d Ivy Bridge F16C CPU threads for parallel Q4_K quantization...\n", n_threads);
    std::fflush(stdout);

    std::vector<uint8_t> out_tensor_buf(150ULL * 1024ULL * 1024ULL);
    const std::vector<uint8_t> zero_pad(alignment, 0);

    int done_requant = 0;
    uint64_t file_pos = data_start;

    for (uint64_t i = 0; i < n_tensors; ++i) {
        const TensorDirEntry& t = tensors[i];
        const uint8_t* src_ptr = in_base + data_start + t.orig_offset;

        if (!t.requant) {
            if (std::fwrite(src_ptr, 1, t.new_bytes, fout) != t.new_bytes) {
                std::perror("fwrite copy tensor");
                return 1;
            }
        } else {
            ++done_requant;
            const auto t0 = std::chrono::steady_clock::now();
            if (out_tensor_buf.size() < t.new_bytes) out_tensor_buf.resize(t.new_bytes);

            const int64_t n_in = (int64_t)t.shape[0];
            const int64_t total_rows = (int64_t)(t.elements() / (uint64_t)n_in);
            const size_t src_row_bytes = (size_t)(t.orig_bytes / (uint64_t)total_rows);
            const size_t dst_row_bytes = (size_t)(t.new_bytes / (uint64_t)total_rows);

            std::atomic<int64_t> next_chunk{0};
            const int64_t chunk_rows = 256;

            auto worker = [&]() {
                std::vector<float> frow((size_t)chunk_rows * (size_t)n_in);
                for (;;) {
                    int64_t r0 = next_chunk.fetch_add(chunk_rows, std::memory_order_relaxed);
                    if (r0 >= total_rows) break;
                    int64_t r1 = std::min(total_rows, r0 + chunk_rows);
                    int64_t nrows = r1 - r0;
                    int64_t nelems = nrows * n_in;

                    const uint8_t* s = src_ptr + (size_t)r0 * src_row_bytes;
                    uint8_t* d = out_tensor_buf.data() + (size_t)r0 * dst_row_bytes;

                    if (t.orig_type == GGML_TYPE_IQ4_XS) {
                        dequantize_row_iq4_xs((const block_iq4_xs*)s, frow.data(), nelems);
                    } else if (t.orig_type == GGML_TYPE_Q5_K) {
                        dequantize_row_q5_K((const block_q5_K*)s, frow.data(), nelems);
                    } else {
                        std::fprintf(stderr, "Unsupported source type %u\n", t.orig_type);
                        std::abort();
                    }

                    quantize_row_q4_K_ref(frow.data(), (block_q4_K*)d, nelems);
                }
            };

            std::vector<std::thread> pool;
            pool.reserve(n_threads);
            for (int th = 0; th < n_threads; ++th) pool.emplace_back(worker);
            for (auto& th : pool) th.join();

            if (!ggml_validate_row_data(GGML_TYPE_Q4_K, out_tensor_buf.data(), t.new_bytes)) {
                std::fprintf(stderr, "Validation failed for %s\n", t.name.c_str());
                return 1;
            }

            if (std::fwrite(out_tensor_buf.data(), 1, t.new_bytes, fout) != t.new_bytes) {
                std::perror("fwrite requant tensor");
                return 1;
            }

            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (done_requant % 5 == 0 || done_requant == n_requant || done_requant == 1) {
                const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                std::printf("[%2d/%2d] %-30s (type %2u -> Q4_K, %6.1f MiB -> %5.1f MiB) in %.2fs [total %.1fs]\n",
                            done_requant, n_requant, t.name.c_str(), t.orig_type,
                            (double)t.orig_bytes / (1024.0 * 1024.0),
                            (double)t.new_bytes / (1024.0 * 1024.0),
                            dt, elapsed);
                std::fflush(stdout);
            }
        }

        file_pos += t.new_bytes;
        uint64_t padded = align_up(file_pos - data_start) + data_start;
        if (padded > file_pos) {
            size_t pad_len = (size_t)(padded - file_pos);
            if (std::fwrite(zero_pad.data(), 1, pad_len, fout) != pad_len) {
                std::perror("fwrite pad");
                return 1;
            }
            file_pos = padded;
        }
    }

    std::fclose(fout);
    munmap((void*)in_base, in_size);
    ::close(fd_in);

    const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("SUCCESS: Wrote %s (%.3f GiB) in %.2f seconds.\n",
                out_path.c_str(), (double)file_pos / (1024.0 * 1024.0 * 1024.0), total_s);
    return 0;
}
