#include "loader.h"
#include "shape.h"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

using namespace fastnano;
namespace fs = std::filesystem;

#ifndef _WIN32
static std::atomic<int> reads{0};
extern "C" ssize_t __real_pread(int, void *, size_t, off_t);
extern "C" ssize_t __wrap_pread(int fd, void *buf, size_t n, off_t offset) {
    ++reads;
    return __real_pread(fd, buf, n, offset);
}
#endif

namespace {
struct Fixture {
#ifdef _WIN32
    std::string dir = (fs::temp_directory_path() / ("fastnano-loader-" + std::to_string(_getpid()))).string();
    Fixture() {
        if (!fs::create_directory(dir)) throw std::runtime_error("create_directory");
    }
#else
    char dir[32] = "/tmp/fastnano-loader-XXXXXX";
    Fixture() {
        if (!mkdtemp(dir)) throw std::runtime_error("mkdtemp");
    }
#endif
    ~Fixture() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

struct Field { const char *name; int rows, cols; };
constexpr Field fields[] = {
    {"w1.weight", ExpertDim, Latent / 2}, {"w1.weight_scale", ExpertDim, Latent / 32},
    {"w2.weight", Latent, ExpertDim / 2}, {"w2.weight_scale", Latent, ExpertDim / 32}
};

struct Shard {
    std::ostringstream header;
    std::string payload;
    void add(const char *name, int i, const char *type = "U8") {
        auto [key, rows, cols] = fields[i];
        if (!payload.empty()) header << ',';
        header << '"' << name << '.' << key << R"(":{"dtype":")" << type
               << R"(","shape":[)" << rows << ',' << cols << R"(],"data_offsets":[)"
               << payload.size() << ',' << payload.size() + rows * cols << "]}";
        payload.append(rows * cols, char(i + 1));
    }
    void save(const std::string &dir, int index) const {
        auto meta = "{" + header.str() + "}";
        uint64_t bytes = meta.size();
        std::ofstream f(dir + "/consolidated-0000" + std::to_string(index) + "-of-00004.safetensors",
                        std::ios::binary);
        f.write(reinterpret_cast<const char *>(&bytes), sizeof(bytes)) << meta << payload;
    }
};
}

int main() {
    Fixture fixture;
    std::ofstream(fs::path(fixture.dir) / "params.json", std::ios::binary)
        << R"({"hybrid_layer_pattern":")" << Pattern << R"(","dim":3072,"vocab_size":262144,
        "n_heads":16,"head_dim":256,"n_kv_heads":1,"norm_eps":1e-5,"nope":"nope",
        "squared_relu_tanh_clamp_scale":16,"residual":{"wide_residual":{"num_residuals":3}},
        "gdp":{"num_householder":3,"n_qk_heads":24,"n_v_heads":24,"qk_head_dim":128,"v_head_dim":64},
        "dsa":{"topk":2048,"head_dim":128,"n_heads":4,"fp8_kv_cache":true},
        "moe":{"routed_scale":3.16,"renorm_strategy":"NORMALIZED_SIGMOID","num_experts_per_tok":10,
        "num_experts":512},"quantization":{"block_size_in":32},"converted":{"PackMxfp4RoutedExperts":true}})";
    Shard shards[4];
    for (int i = 0; i < 4; ++i) {
        shards[0].add("packed", i);
        shards[1].add("gapped", i);
        if (i == 1) shards[1].add("unrelated", 1);
        shards[2 + i / 2].add("split", i);
    }
    for (int i = 0; i < 4; ++i) {
        shards[1].add("reordered", 3 - i);
        shards[2].add("invalid", i, i == 3 ? "I8" : "U8");
    }
    for (int i = 0; i < 4; ++i) shards[i].save(fixture.dir, i + 1);
    Reader reader(fixture.dir);
#ifndef _WIN32
    reads = 0;
#endif
    auto check = [&](const char *key, int count) {
        auto out = std::make_unique<Expert>();
        reader.expert(key, out.get(), -1);
        reader.flush(4);
#ifndef _WIN32
        if (reads.exchange(0) != count) throw std::runtime_error("unexpected pread count");
#endif
        if (!std::equal(shards[0].payload.begin(), shards[0].payload.end(),
                        reinterpret_cast<const char *>(out.get())))
            throw std::runtime_error(key);
    };
    check("packed", 1);
    check("gapped", 4);
    check("reordered", 4);
    check("split", 4);
    auto invalid = std::make_unique<Expert>();
    try {
        reader.expert("invalid", invalid.get(), -1);
    } catch (const std::runtime_error &e) {
        // Earlier fields must not have been queued before the invalid one.
        reader.finish(1);
        if (!std::string_view(e.what()).ends_with("invalid.w2.weight_scale")) throw;
#ifndef _WIN32
        if (reads != 0) throw std::runtime_error("queued invalid expert");
#endif
        const auto *p = reinterpret_cast<const unsigned char *>(invalid.get());
        if (std::any_of(p, p + sizeof(Expert), [](unsigned char b) { return b != 0; }))
            throw std::runtime_error("partially loaded invalid expert");
        return 0;
    }
    throw std::runtime_error("accepted invalid scale type");
}
