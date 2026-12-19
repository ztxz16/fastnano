# fastnano

只运行 **NemoChonk Nano 95B A7B Preview** 原始四分片权重。入口是一个 Linux 程序和一个 C++20 接口，分词、图片、工具调用、HTTP 服务与调度都在进程内。构建和推理不需要 FastLLM、Python、PyTorch 或在线下载。


## 快速运行

以下命令面向 Linux x86-64、glibc 和 NVIDIA GPU。需要 CUDA 工具包（含 cuBLAS、CUB）和 NCCL 开发包。其余依赖可从系统安装。

```bash
sudo apt-get install build-essential cmake ninja-build libpcre2-dev rapidjson-dev libstb-dev
cmake -S . -B build -G Ninja -DFASTNANO_ARCH=120f
cmake --build build --target fastnano -j 8

MODEL=/data/NemoChonk-Nano-95B-A7B-Preview
./build/fastnano "$MODEL" "23 + 19 等于几？只返回数字。" --max-tokens 256
./build/fastnano "$MODEL" "审查这个补丁。" --mtp 3 --draft-min-p auto
./build/fastnano "$MODEL" "这张图中有什么？" --image example.png
```

目录下需要 `params.json`、`tekken.json` 和 `consolidated-00001-of-00004.safetensors` 到 `consolidated-00004-of-00004.safetensors`。模型文件不随项目分发。开发时可以用 `--ids` 打印带模板的输入 token，不加载模型。默认模板强度是 `--effort low`，另有 `high`、`max`。思考部分计入生成长度。

### 常驻服务

```bash
./build/fastnano "$MODEL" --port 8000 --batch 4 --context 8192 --vision 3025
```

默认监听本机 IPv4，模型名为 `fastnano`，可用 `--host` 和 `--model-name` 修改。日志打印 `ready (sealed)` 后开始接收请求。进程本身不提供鉴权、TLS 和外部工具执行。

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/v1/models
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"fastnano","messages":[{"role":"user","content":"用 C++ 写一个二分查找。"}],"max_tokens":512,"stream":true}'
curl -s http://127.0.0.1:8000/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"fastnano","input":"计算 23 + 19","max_output_tokens":256}'
```

- 支持 Chat Completions 和 Responses 的非流式与 SSE、一请求一候选、停止词、推理文本、工具选择和结果回传。工具选择支持 `auto`、`none`、`required` 与指定函数。只在参数构成完整 JSON 对象时提交工具调用。由客户端执行工具并发回对应 ID。没有约束式 JSON Schema 解码或完整 schema 验证。
- 采样使用 `temperature`、`top_k`、`top_p`，先截 Top-K 再计算 Top-P。温度默认 0，`do_sample=false` 强制贪心。CLI 可用 `--temperature 0.8 --top-k 20 --top-p 0.95 --seed 17`，种子按进程使用，批次顺序会改变随机数消耗。
- 视觉为 BF16 Pixtral。服务启动时指定 `--vision` 预留每请求图像特征行数，单张最大 3025，默认纯文本。内联 PNG、JPEG、BMP 和 GIF 首帧使用 `data:image/...;base64,...`，不抓取远程地址。图片请求不复用文本快照。图像最长边缩至 1540 像素以内，按 28 像素对齐，用面积加权重采样，可能与旧版 Pillow 插值不同。
- 服务每副本预留 1 至 128 个槽，默认 4。空闲时同一轮就绪的文本请求最多 4 路合批 Prefill，不延时凑批。每路按 2 至 128 行、129 行至分块上限分组。开启前缀缓存时按快照边界分段。单卡全驻留支持槽内命中后合批处理新增内容，兼容的短尾段也会合批。需要跨槽恢复的请求、图像、分层推理及不兼容的输入沿用单路处理。合批可缩短整批时间，最先返回的请求可能多等一段时间。
- 已有请求在生成时，服务优先处理最早到达的待处理文本。单卡全驻留、至少两槽、默认 4096 行分块时，新请求的 1024 至 4096 行未命中部分可在层间暂停，让其他槽继续 Decode。暂停期间自动贪心模式每路先生成一个 token，补位完成后恢复动态 MTP。快照命中和超出一块的输入仍一次处理。这样能缩短生成停顿，部分新请求的首 token 会晚到。
- Decode 每轮最多合并 4 路，允许不同采样参数和长度，完成或取消后复用槽位。分词后优先选择持有最长匹配快照的空闲槽，无匹配时优先选空白槽。常用前四槽的组合预先捕获 CUDA Graph，其他组合执行相同的预分配算子。超出并发的连接在监听队列等待。
- HTTP 使用 `Content-Length`，一次连接处理一次请求。文本请求含头部上限 4 MiB，启用视觉后 16 MiB，图片解码限制 1600 万像素。JSON 嵌套上限 64，结构符号计数小于 24000，工具定义最多 64 个，单次回答最多 32 个调用。文本和思考各有 2 MiB 缓冲区，工具累计 1 MiB，响应缓冲区 8 MiB。

## 模型和内存

```bash
# 显存受限，冷 KV 和暂未驻留专家使用映射主存
./build/fastnano "$MODEL" "检查竞态条件。" --context 524288 --resident 16384 --budget-mib 32768

# 双卡张量并行，主卡 0，另一张卡 1。--tp 接收另一个设备号
./build/fastnano "$MODEL" --device 0 --tp 1 --tp-backend nccl --port 8000 \
  --context 13312 --batch 4 --budget-mib 35512 --mtp 3 --draft-min-p auto

# 两卡依次执行模型的前后两段
./build/fastnano "$MODEL" --device 0 --pipeline 1 --port 8000 --batch 4

# 两张卡各加载一份完整模型，按连接分发
./build/fastnano "$MODEL" --replicas 0,1 --port 8000 --batch 4
```

设备号是 CUDA 可见设备的相对编号。显存用量随槽数、上下文和 MTP 深度变化。单卡 4 槽、每槽 6144 token、关闭前缀缓存和视觉时，普通模式和三步 MTP 的引擎分配实测约 60.0 和 62.2 GiB，另需留出 CUDA 上下文、图和库的空间。显存较少时应按机器设置预算。表中数值为每个副本的配置。

| 参数 | 用途 |
|---|---|
| `--readers 24` | 1 至 64 个并行读取线程。主存专家直接读入最终映射位置。GPU 路径每线程最多使用两块 8 MiB 锁页中转区，异步 DMA 写到最终矩阵或对应 TP 分片。加载完成后回收中转区。 |
| `--context 8192` | 每槽最大长度，上限 1048576。输入长度加输出长度减一不能超过该值。CLI 默认生成上限为 2048，HTTP 可在请求中设置。 |
| `--resident 0` | 0 表示 KV 全驻留。正数指定驻显存的前缀长度。目标模型每个位置占 8 KiB KV 和 2 KiB 常驻索引。草稿 KV 和索引全驻留。 |
| `--host-mib` | 所有槽的冷 KV 预算。主存专家、快照和 HTTP 缓冲区单独计费。 |
| `--slots 512` | 每层专家容量上限，最少 10。基础槽数不足 512 时，主存保留约 44.625 GiB 原始打包专家。需要足够的可锁页主存。 |
| `--budget-mib 0` | 正数应用于每张卡的模型规划，取空闲显存与该数的较小值，扣除固定分配及 1 GiB 余量后计算槽数。视觉单独分配。驱动、图、第三方库等可能导致进程总占用高于数字。 |
| `--prefill 4096` | 每路全驻留分块上限，64 至 4096 的 64 倍数。单卡全驻留默认分块下，按显存余量为合批预留最多 16384 行工作区。显式规划预算或手动减少专家容量时沿用 64 行分块。SM120 系列在满足容量和形状条件时自动使用 MXFP8 稠密投影。 |
| `--prefix` / `--no-prefix` | 服务默认开启，CLI 默认关闭。每槽保留一次 64 token 对齐的状态快照。MTP 还核对下一 token。 |
| `--records 8 --prefix-mib 512` | 服务默认的跨槽主存 LRU 快照上限。任一为 0 仅保留槽内快照。重复请求的命中量见用量中的 `cached_tokens`。不同副本独立。每阶段预算不超过 512 MiB 时优先使用页锁定主存，申请失败或超过该值时使用普通主存。 |
| `--mtp 0` | 支持 1 至 3 步。每轮先起草，再验证和回滚。采样按 min(1,p/q) 接受，首次拒绝后按正残差补采。 |
| `--draft-min-p 0` | 0 固定步数，正值按置信度截短，`auto` 根据并发、接受和耗时调整，可切回普通合批。单卡全显存的贪心生成可先试 `--mtp 3 --draft-min-p auto`。 |
| `--tp-backend auto` | 双向可访问时走 P2P，否则走 NCCL。可强制 `p2p` 或 `nccl`。两卡按行分担路由专家 W1、W2 和词表头，其他模块留在主卡。 |
| `--pipeline` / `--replicas` | 分层按 20 + 20 块执行，与 TP、MTP 互斥。多副本使用独立进程和 SO_REUSEPORT，每个副本各有 `--batch` 个槽，不能与 TP 或分层组合。 |

**动态 MTP** 在单卡贪心时，只为草稿计算前 32768 个词和该请求最近 4096 个 token 中的其他词。目标模型仍在完整的 262144 词上验证。罕见词较多时接受率可能下降。固定宽度、正阈值、采样和 TP 仍使用完整草稿词表。

**弹性专家借页**与常驻 KV 共用一个分配。所有槽当前最深位置决定可借空间，写入前先收回本轮需要的 KV，包括 MTP 验证行。可用容量达到每层 512 个专家时切到全驻留路径。释放槽后，如果有主存快照，运行时可归还该槽的全部 KV。容量不足一个完整槽或已全驻留时不会借页。

## 预热和分配约束

`open()` 规划权重、KV、草稿、采样和快照，`warm()` 建立矩阵计划、通信和常用图，`seal()` 对整个进程的所有线程生效。CLI 与服务自动执行以上步骤，正常停机才调用 `unseal()`。没有环境变量或 CLI 开关可在运行中放行分配。预分配缓冲区内移动数据或改变有效长度不会向系统申请新内存。

- Linux/glibc 动态符号拦截覆盖公开的 malloc、calloc、realloc、对齐分配等，以及通过这些入口执行的 C++ new。按调用地址识别驱动的 libcuda 和 libnvidia 系列模块。工程直接链接的 CUDA 分配和主机注册接口还会经过链接器拦截。违规在调用前记录操作和模块并以 **86** 退出，禁止临时解除限制或回退到动态申请。
- 独立的 `test_device` 用 CUPTI 在真实推理中检查共享库向驱动提交的分配、地址预留和主存注册等调用。此测试与主机拦截分开运行，因为 CUPTI 自身会在图回放时分配。正式程序不链接 CUPTI。
- 以上约束针对可拦截的入口，不能观察 glibc 私有符号、直接系统调用、自定义内存池内部或驱动内部的一切行为。首次触页和显存常驻变化也可能改变外部监控数值。接入其他库、换驱动后请重跑两组检查。

## 迭代与验收

```bash
# 平时只构建需要的目标
ninja -C build -j8 fastnano
# 可选的快速编译，使用支持 --Ofast-compile 的 nvcc，正式测速使用 Release 默认值
cmake -S . -B build-dev -G Ninja -DFASTNANO_QUICK=ON -DBUILD_TESTING=OFF
ninja -C build-dev -j8 fastnano
# 无权重测试
ninja -C build -j8
ctest --test-dir build --output-on-failure
# 实权重测试，双卡变体需要能看到设备 0 和 1
for mode in plain packed mtp many cold pipe tp nccl hybrid elastic tp-elastic; do
  ./build/test_runtime "$MODEL" "$mode" || break
  ./build/test_device "$MODEL" "$mode" || break
done
```

`test_device` 和 `test_driver_guard` 仅在 CMake 找到 CUDA::cupti 时生成。弹性测试使用 72 GB 卡的预算来验证跨过 512 槽边界，显存更小的卡需要另选预算。切换架构时使用 `-DFASTNANO_ARCH=...` 指定一个编译器支持的目标。本次只在 SM120f 上完成实机回归。

- [C++ 接口和源码导读](docs/development.md)
- [授权与来源](NOTICE)
