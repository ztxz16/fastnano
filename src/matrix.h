#pragma once
#include "device.cuh"
#include "storage.cuh"
#include <cublas_v2.h>
#include <map>
#include <tuple>

namespace fastnano {

constexpr int TileN = 8, TileM = 4;
struct MatrixEngine {
    cublasHandle_t h = nullptr;
    cudaStream_t stream = nullptr;
    half *a = nullptr, *b = nullptr;
    float *c = nullptr;
    unsigned *bad = nullptr;
    static constexpr int Elements = 12 << 20, Out = 6 << 20;
    static constexpr int MaxCols = 8192, MaxRows = 24576;
    static constexpr int RowWords = MaxRows / 32, ColWords = MaxCols / 32;

    // Match the real 64-token snapshot boundary. Padding it to 128 can
    // change the cuBLAS reduction order and the router's top experts.
    static constexpr int planColumns(int n) {
        return (n + ProjectionRows - 1) / ProjectionRows * ProjectionRows;
    }
    static bool eligible(int n, int rows) { return n >= 128 && rows % 8 == 0; }

    // The GEMM only sees engine-owned planes. One capture per shape is
    // sufficient for all layers, with no cuBLAS planning after seal().
    using Key = std::tuple<int, int, int>;
    std::map<Key, cudaGraphExec_t> plans;

    void init(Storage &gpu, cudaStream_t s);
    ~MatrixEngine() { close(); }
    void close();
    void prepare(int n, int rows, int k);
    template<class T>
    void multiply(int n, int rows, int k, const BF *weight, const BF *src, T *out, int lhs, int dst);
    void relayTo(int n, int m, int k, const BF *weight, const BF *src, BF *stage, BF *out, int ld, SideStream &relay);
private:
    void gemm(int rows, int cols, int k, bool planning);
    template<class T, class Flush = std::nullptr_t>
    void run(int n, int m, int k, const BF *weights, const BF *x, int pitch, T *dst, int ld, bool planning = false,
             Flush flush = nullptr);
};

} // namespace fastnano
