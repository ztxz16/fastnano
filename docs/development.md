# 开发导读

## 一次请求的路径

1. [main.cpp](../src/main.cpp) 解析参数，按需建立 Tekken 和视觉塔，创建模型和服务。所有张量、KV、草稿、输出缓冲区和常用执行图在进入主循环前就绪。
2. [loader.cpp](../src/loader.cpp) 解析参数和四份 safetensors 头。模型尺寸集中在 [shape.h](../src/shape.h)。[weights.cuh](../src/weights.cuh) 给每个张量指定目标地址、类型、形状和分片。读取任务按目标设备和文件偏移分组，工作线程能接手其他队列。保持原始 MXFP4 专家记录，部分矩阵在设备原地转换，Prefill 与 Decode 可复用已按 MXFP8 舍入的稠密权重打包副本。
3. [server.cpp](../src/server.cpp) 负责非阻塞请求、模板、工具、流式事件、完成和取消。[text.cpp](../src/text.cpp) 处理正则分段和 BPE，正则栈、归并节点、堆和词表在启动时准备好。[image.cpp](../src/image.cpp) 复用固定池解码图片，[vision.cu](../src/vision.cu) 输出设备上的视觉特征。
4. [fastnano.cu](../src/fastnano.cu) 的 `run` 选择最长匹配快照，按本轮占用调整 KV 边界，执行 Prefill 或单步 Decode。`decodeBatch` 合并独立请求。`speculate` 使用 [mtp.cuh](../src/mtp.cuh) 和 [sampling.cu](../src/sampling.cu) 提议、验证、回滚和补写状态。验证按 1、2、3、4、6、8、9、12、16 行复用权重，TP 词表交换保留 4 行分块。每路只保存可能回退到的状态，全部接受时直接保留最新状态。拒绝时一次核函数启动同时还原该路 32 层递归状态与卷积历史。
5. [prefill.cuh](../src/prefill.cuh) 负责稠密投影和流水重叠，[grouped.cuh](../src/grouped.cuh) 负责分组专家，[attention.cuh](../src/attention.cuh) 负责稀疏检索，[batch.cuh](../src/batch.cuh) 提供批量投影。预热和执行共用相同投影清单。只有 GEMM 工作区按行数向上对齐，注意力、路由和 KV 仍按真实长度执行。
6. [cache.cuh](../src/cache.cuh) 和 [lru.cuh](../src/lru.cuh) 处理专家命中和淘汰。[tensor_parallel.cuh](../src/tensor_parallel.cuh) 管理两卡分片、激活交换和词表合并。NCCL 在预热时建立定长传输图，非捕获路径复用预分配收发缓冲。
7. [guard.cpp](../src/guard.cpp) 拦截分配。检查失败时退出码为 86，标准错误中会给出模块及其可执行段内偏移。调试时先确认触发的是调用者、CUDA 库还是附加的性能分析器。

## 最小 C++ 调用

在项目 CMakeLists.txt 中增加 `fastnano_program(example example.cpp)`，这样会链接与 CLI 相同的分配拦截对象和链接选项。调用方也受全进程拦截限制。所有线程、缓冲区、模型、文件及必要的第三方运行时需在封锁前初始化，最后一个推理完成后才可解除。

```cpp
#include "fastnano.h"
#include <cstdio>
#include <memory>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    fastnano::Config c;
    c.directory = argv[1];
    c.maxTokens = 4096;
    using Model = std::unique_ptr<fastnano::Engine, decltype(&fastnano::close)>;
    Model m(fastnano::open(c), fastnano::close);
    fastnano::warm(m.get());

    int input[] = {1};
    int output[16];
    fastnano::seal();
    output[0] = fastnano::step(m.get(), 0, input, 1, true);
    for (int i = 1; i < 16; ++i) output[i] = fastnano::step(m.get(), 0);
    fastnano::release(m.get(), 0);
    fastnano::unseal();
    for (int token : output) std::printf("%d ", token);
    std::puts("");
}
```

- 原始 token 输入跳过模板。文本可额外链接 `fastnano_text`，构造 `Tekken`，给输出向量提前 `reserve(maxTokens)`，调用 `chat`。图像用负数 `-(i+1)` 指向第 i 行 BF16 视觉特征。图像只在新请求中使用。
- `step` 在 `fresh=true` 时开启一个请求并返回首个 token。后续省略输入即消费上一步结果。可选 logits 输出需要 262144 个 FP32 值，逐层跟踪需要 40 × 3 × 3072 个 BF16 位模式，跟踪不适用于分层模式。
- `idleLane(m, ids, count)` 在空闲槽中优先选择可直接复用设备快照的槽，全部占用则返回 -1。调用不会占用该槽。使用 `step` 时需要串行完成选择与首步提交。图片请求传空指针，避免复用文本。
- `prefill(m, prompts, count)` 在引擎锁内为 1 至 4 个新文本请求选择槽位并执行首步。调用前至少留一个空闲槽。每个 `Prompt` 提供 `ids`、`count` 和可选的 `sampling`，`lane` 默认为 -1，也可以显式提供互异的空闲槽。函数按数组顺序处理开头能合并的一组，返回处理数量。读取这些条目的 `lane`、首个 `token` 和复用长度 `reused`，剩余条目在空槽足够时继续提交。示例见 [bench.cpp](../tests/bench.cpp)。
- `ForwardPass` 用 `packed` 表示长度可不同的 Prefill 请求，用 `lanes` 表示等宽的 Decode 或 MTP 验证。每路一行时执行 Decode，多行时执行验证。`draftPrefilled` 表示尾段已经写好草稿 KV，处理最后一行时跳过草稿推进。
- 合批在同一块工作区内按请求连续排列真实行。GDP 每路独立推进状态和卷积历史，注意力按路复用临时缓冲区，MoE 将所有路的路由一起分组。路由、稠密层和索引键等对归约顺序敏感的投影复用逐路计划。稀疏层在专家启动前借用 `w.expertUp`，索引评分与位置筛选按可用空间一次处理 64 至 512 行查询，注意力仍按 64 行回收临时空间。MTP 用该路的目标隐藏行和下一 token 补写草稿 KV，草稿层残差行距为 `Hidden`，主模型为 `Streams * Hidden`。
- 单卡全驻留的槽内快照可直接从命中处合批。每路带上已复用行数，稀疏检索按绝对位置决定是否投影查询。所有路已到达快照边界时跳过第一段。快照之后有 2 到 63 个待处理行且合计不超过工作区时再次合批，最后一行保留 Decode 投影。跨槽主存恢复会同步恢复 token 历史，供草稿候选表使用。
- 主存快照按 LRU 淘汰，优先在空洞内分配，必要时仅移动填补空间所需的记录。每阶段最多尝试锁页 512 MiB。合批时先冻结所有槽的快照，再让写回和尾段推理重叠。回收记录或返回前等待写回完成。预热后无需另行申请缓存空间。测试覆盖跨槽迁移、短增量跨越 2048 行检索边界、重复命中时混合贪心与 top-1 采样，以及短尾段逐路执行。
- `prefillSlice(m, prompt)` 用于在滚动补位时插入 Decode。返回 false 表示槽已保留，下次必须用相同输入、采样参数和槽继续，返回 true 后才能读取首 token。每个引擎最多暂停一个请求，期间只对其他槽调用无输入的 `step`、`batch` 或 `speculate`，也可 `release`，释放暂停槽即取消。两次调用之间保持输入内存有效。暂存区复用专家中间缓冲的空闲部分，保存最多 16 行的残差、更新和旁路输出，不能穿插其他 Prefill。详见 [runtime.cpp](../tests/runtime.cpp)。
- `batch` 一次推进 2 至 4 路。`speculate` 一次推进 1 至 4 路，传入严格递增且互异的有效槽号，采样参数按相同顺序排列。全部贪心时传空指针。每槽剩余上下文至少要覆盖本轮验证宽度。上层可参考 [app.h](../src/app.h) 的 Batch。
- `speculate` 返回实际草稿宽度 w，第 i 路的有效 token 从 `out[i*(w+1)]` 起，共 `counts[i]` 个。最大批次分配 `int out[16], counts[4]`。自动模式可能返回 w=0。每轮固定起草数由 limit 指定，minP=-1 开启自适应。单卡自动贪心的草稿候选集包含前 32768 个 ID 和最近 4096 个 token 中去重的其他有效 ID。仅用候选分布估计草稿置信度。目标词表保持完整，传入非空采样参数或启用 TP 时也使用完整的草稿分布。
- 多路自动模式按并发数和采样方式分别统计普通与推测轮次。耗时和实际提交的 token 数使用相同权重更新，再计算单位输出耗时，定期重试另一条路径。暂停 Prefill 时，自动贪心每路只提交一个 token，保持草稿 KV 同步，这些强制单步不计入路径比较。
- `stats` 提供当前专家槽数、缓存命中、最近前缀复用量与主模型分配统计，`draftStats` 提供提议、接受和各合批宽度的累计次数。正式应用须在调用接口前验证长度、参数与容量。封锁期间的异常路径也受分配拦截约束。

## 调试建议

建议只编译一个实际使用的 GPU 架构。改服务或文件读取时，Ninja 只重编普通 C++ 与相关链接目标。改视觉或采样时只重编对应 CUDA 单元。当前模型 CUDA 核心集中为一个翻译单元，多个头文件共享设备端内联逻辑，无需设备端跨单元链接。默认用 Release 和 nvcc 并行编译。开发构建只用于迭代，不用其结果作正式性能承诺。

新增请求字段要同时考虑输入容量、每槽状态重置、输出上限与断连。新增算子先为最坏形状划好空间，并在 `prepare` 触达首次使用会分配的代码。把不规则尾块、冷 KV、不同草稿验证宽度和非常用槽组合都加入测试。新增分配入口同时补 [负向用例](../tests/guard.cpp) 和 [设备检查](../tests/device_audit.cpp)。
