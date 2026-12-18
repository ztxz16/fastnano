# 开发导读

## 一次请求的路径

1. [main.cpp](../src/main.cpp) 解析参数，按需建立 Tekken 和视觉塔，创建模型和服务。所有张量、KV、草稿、输出缓冲区和常用执行图在进入主循环前就绪。
2. [loader.cpp](../src/loader.cpp) 解析参数和四份 safetensors 头。模型尺寸集中在 [shape.h](../src/shape.h)。[weights.cuh](../src/weights.cuh) 给每个张量指定目标地址、类型、形状和分片。读取任务按目标设备和文件偏移分组，工作线程能接手其他队列。保持原始 MXFP4 专家记录，部分矩阵在设备原地转换，预填充还可另存打包稠密副本。
3. [server.cpp](../src/server.cpp) 负责非阻塞请求、模板、工具、流式事件、完成和取消。[text.cpp](../src/text.cpp) 处理正则分段和 BPE，正则栈、归并节点、堆和词表在启动时准备好。[image.cpp](../src/image.cpp) 复用固定池解码图片，[vision.cu](../src/vision.cu) 输出设备上的视觉特征。
4. [nano.cu](../src/nano.cu) 的 `run` 选择最长匹配快照，按本轮占用调整 KV 边界，执行 Prefill 或单步 Decode。`decodeBatch` 合并独立请求。`speculate` 使用 [mtp.cuh](../src/mtp.cuh) 和 [sampling.cu](../src/sampling.cu) 提议、验证、回滚和补写状态。验证阶段允许一次读取稠密权重计算 8 行，TP 词表交换保留 4 行分块。拒绝时一次核函数启动同时还原该路 32 层递归状态与卷积历史。
5. [prefill.cuh](../src/prefill.cuh) 负责稠密投影和流水重叠，[grouped.cuh](../src/grouped.cuh) 负责分组专家，[attention.cuh](../src/attention.cuh) 负责稀疏检索，[batch.cuh](../src/batch.cuh) 提供批量投影。预热和执行共用相同投影清单。只有 GEMM 工作区按行数向上对齐，注意力、路由和 KV 仍按真实长度执行。
6. [cache.cuh](../src/cache.cuh) 和 [lru.cuh](../src/lru.cuh) 处理专家命中和淘汰。[tensor_parallel.cuh](../src/tensor_parallel.cuh) 管理两卡分片、激活交换和词表合并。NCCL 在预热时建立定长传输图，非捕获路径复用预分配收发缓冲。
7. [guard.cpp](../src/guard.cpp) 拦截分配。检查失败时退出码为 86，标准错误中会给出模块及其可执行段内偏移。调试时先确认触发的是调用者、CUDA 库还是附加的性能分析器。

## 最小 C++ 调用

在项目 CMakeLists.txt 中增加 `nano_program(example example.cpp)`，这样会链接与 CLI 相同的分配拦截对象和链接选项。调用方也受全进程拦截限制。所有线程、缓冲区、模型、文件及必要的第三方运行时需在封锁前初始化，最后一个推理完成后才可解除。

```cpp
#include "nano.h"
#include <cstdio>
#include <memory>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    nano95::Config c;
    c.directory = argv[1];
    c.maxTokens = 4096;
    using Model = std::unique_ptr<nano95::Nano, decltype(&nano95::close)>;
    Model m(nano95::open(c), nano95::close);
    nano95::warm(m.get());

    int input[] = {1};
    int output[16];
    nano95::seal();
    output[0] = nano95::step(m.get(), 0, input, 1, true);
    for (int i = 1; i < 16; ++i) output[i] = nano95::step(m.get(), 0);
    nano95::release(m.get(), 0);
    nano95::unseal();
    for (int token : output) std::printf("%d ", token);
    std::puts("");
}
```

- 原始 token 输入跳过模板。文本可额外链接 `nano_text`，构造 `Tekken`，给输出向量提前 `reserve(maxTokens)`，调用 `chat`。图像用负数 `-(i+1)` 指向第 i 行 BF16 视觉特征。图像只在新请求中使用。
- `step` 在 `fresh=true` 时开启一个请求并返回首个 token。后续省略输入即消费上一步结果。可选 logits 输出需要 262144 个 FP32 值，逐层跟踪需要 40 × 3 × 3072 个 BF16 位模式，跟踪不适用于分层模式。
- `idleLane(m, ids, count)` 在空闲槽中优先选择可直接复用设备快照的槽，全部占用则返回 -1。调用不会占用该槽。需要像 HTTP 事件循环那样串行完成选择与首步提交。图片请求传空指针，避免复用文本。
- `batch` 一次推进 2 至 4 路。`speculate` 一次推进 1 至 4 路，传入严格递增且互异的有效槽号，采样参数按相同顺序排列。全部贪心时传空指针。每槽剩余上下文至少要覆盖本轮验证宽度。上层可参考 [app.h](../src/app.h) 的 Batch。
- `speculate` 返回实际草稿宽度 w，第 i 路的有效 token 从 `out[i*(w+1)]` 起，共 `counts[i]` 个。最大批次分配 `int out[16], counts[4]`。自动模式可能返回 w=0。每轮固定起草数由 limit 指定，minP=-1 开启自适应。
- `stats` 提供当前专家槽数、缓存命中、最近前缀复用量与主模型分配统计，`draftStats` 提供提议、接受和各合批宽度的累计次数。正式应用须在调用接口前验证长度、参数与容量。封锁期间的异常路径也受分配拦截约束。

## 调试建议

建议只编译一个实际使用的 GPU 架构。改服务或文件读取时，Ninja 只重编普通 C++ 与相关链接目标。改视觉或采样时只重编对应 CUDA 单元。当前模型 CUDA 核心集中为一个翻译单元，多个头文件共享设备端内联逻辑，无需设备端跨单元链接。默认用 Release 和 nvcc 并行编译。开发构建只用于迭代，不用其结果作正式性能承诺。

新增请求字段要同时考虑输入容量、每槽状态重置、输出上限与断连。新增算子先为最坏形状划好空间，并在 `prepare` 触达首次使用会分配的代码。把不规则尾块、冷 KV、不同草稿验证宽度和非常用槽组合都加入测试。新增分配入口同时补 [负向用例](../tests/guard.cpp) 和 [设备检查](../tests/device_audit.cpp)。
