# fastnano

只运行 **NemoChonk Nano 95B A7B Preview** 原始四分片权重。Linux 和 Windows 提供原生命令行和 C++20 接口。Linux 还提供进程内 HTTP 服务和多副本调度。构建和推理不需要 FastLLM、Python、PyTorch 或在线下载。


C++ 接口的 `MaxDecodeBatch` 从 16 增至 64，`DraftStats::batches` 的大小随之变化。升级时请用同一版本的 `fastnano.h` 重新编译调用方和库。每个模型的实际解码上限由 `decodeWidth(model)` 返回。

## 公共运行时与验收

构建使用 `fastllm-runtime 0.1.0`。离线源码包已将其放在 `third_party/fastllm-runtime`。开发时可将两个仓库并排放置，或在下方 CMake 配置命令中追加 `-DFASTLLM_RUNTIME_DIR=/path/to/fastllm-runtime`。也可用 `CMAKE_PREFIX_PATH` 指向已安装的同版静态库。构建过程不联网，不需要其余模型引擎。

主存映射由公共库处理。混推时冷专家仍在 GPU 上计算，`--slots` 和 `--budget-mib` 只控制驻留量。

[验收清单](acceptance.json) 声明架构、模型和各项能力的范围。构建完成后执行 `cmake -DBUILD=build -DSM=120 -P /path/to/fastllm-runtime/acceptance/run.cmake` 检查对应 SM 的原生内核及 Hub 接口。模型实测、分配检查和算子跟踪见公共库的 README。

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

单次构建只针对一个架构。SM70 用支持 Volta 的 CUDA 12.9 和 `-DFASTNANO_ARCH=70`，SM80、86、89 分别填 `80`、`86`、`89`。SM70 的 MoE 分组计算用 FP32 累加，SM75 会检查激活值在转换后能否精确表示，必要时逐行回退。

双 RTX 2080 Ti 可用 CUDA 12.8 和 `-DFASTNANO_ARCH=75` 单独编译。`--tp 1` 表示将设备 1 作为主卡 0 的并行伙伴。

### Windows 单进程

在 x64 MSVC 开发者 PowerShell 中使用 CMake 和 Ninja。以下示例对应 SM120、CUDA 12.9 和 MSVC 14.43。`C:/deps` 下需要 `include/rapidjson/document.h`、`include/stb/stb_image.h`、`include/pcre2.h` 和启用 JIT 的静态库 `lib/pcre2-8-static.lib`。本次使用 PCRE2 10.45 和 NVIDIA CCCL 3.1.1 源码目录。工具包自带的 CUB 能编译采样器时可省略 `FASTNANO_CCCL_DIR`。

```powershell
cmake -S . -B build-win -G Ninja -DCMAKE_BUILD_TYPE=Release -DFASTNANO_ARCH=120 `
  "-DCMAKE_PREFIX_PATH=C:/deps" "-DFASTNANO_CCCL_DIR=C:/deps/cccl-3.1.1"
cmake --build build-win --target fastnano test_mapped test_loader test_kernels test_sampling
ctest --test-dir build-win --output-on-failure
$model = 'D:\models\NemoChonk-Nano-95B-A7B-Preview'
.\build-win\fastnano.exe $model "23 + 19 等于几？只返回数字。" --context 2048 --resident 256 --slots 256
```

请确保 CUDA 的 `bin` 在 PATH 中，并为冷专家和冷 KV 留出可锁页主存。Windows 不依赖 NCCL，双卡 TP 需要双向 P2P。`--port`、`--replicas` 和 glibc 分配拦截仅在 Linux 提供。Windows 的 `seal()` 记录预热状态，不拦截分配。

### 常驻服务（Linux）

FastLLM Hub Engine API v1 提供 `GET /v1/capabilities` 查询当前实例、协议、上下文与并发上限。`GET /metrics` 返回 Metrics v1 JSON，包括活跃请求、累计用量、逻辑 KV、推测解码与最近一次耗时。按 `instance` 区分重启，未采集字段为 `null`。多副本模式下每个进程独立计数，不能跨实例计算差值。

在 FastLLM Hub 节点设置可执行文件路径 `FASTLLM_HUB_FASTNANO` 和本地权重目录 `FASTLLM_HUB_FASTNANO_DIR`，均使用绝对路径。用 `fastllm-hub run nano --dry-run` 预览启动方案。独立运行可用 `fastnano --hub-help` 查看统一参数。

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
- 工具历史中，每个调用需有唯一 ID。一个请求最多回放 64 个调用，返回结果按调用 ID 配对并恢复原顺序。Responses 的 `output` 可以连同原始问题和下一条用户消息一起作为下一轮 `input`。推理项返回客户端，重放时不重复写入模型输入。可用 `bash tests/http.sh http://127.0.0.1:8000/v1` 在默认模型名和默认推理强度下验证两种接口。
- 采样使用 `temperature`、`top_k`、`top_p`，先截 Top-K 再计算 Top-P。温度默认 0，`do_sample=false` 强制贪心。CLI 可用 `--temperature 0.8 --top-k 20 --top-p 0.95 --seed 17`，种子按进程使用，批次顺序会改变随机数消耗。
- 视觉为 BF16 Pixtral。服务启动时指定 `--vision` 预留每请求图像特征行数，单张最大 3025，默认纯文本。内联 PNG、JPEG、BMP 和 GIF 首帧使用 `data:image/...;base64,...`，不抓取远程地址。图片请求不复用文本快照。图像最长边缩至 1540 像素以内，按 28 像素对齐，用面积加权重采样，可能与旧版 Pillow 插值不同。
- 服务每副本预留 1 至 128 个槽，默认 4。空闲时同一轮就绪的文本请求最多 4 路合批 Prefill，不延时凑批。单卡和 TP 可从槽内或主存快照恢复，按未命中的长度和工作区容量合批。请求到达同一类快照边界时，剩余的短尾段或仅剩的最后一个 token 也能合批。图像、分层推理和不兼容的输入逐路处理。合批可缩短整批时间，最先返回的请求可能多等一段时间。
- 已有请求在生成时，服务优先处理最早到达的待处理文本。单卡或 TP、至少两槽、分块不小于 1024 行时，新请求需要处理的主体达到 1024 行，就可以在层间暂停，让其他槽继续 Decode。支持从命中位置继续，也支持跨多个分块。暂停期间自动贪心模式每路先生成一个 token，补位完成后恢复动态 MTP。这样能缩短生成停顿，部分新请求的首 token 会晚到。
- 单卡 Blackwell 开启全驻留并行解码、KV 全在显存时，普通 Decode 和自动贪心 MTP 每轮最多合并 64 路。开启整数词表索引时，7 至 64 路可择优验证部分草稿。工作区仅有 64 行时，49 路起直接解码。采样 MTP、指定草稿宽度或阈值、混推和多卡每轮最多 4 路。服务按就绪请求合批，允许不同长度，完成或取消后复用槽位。优先选择持有最长匹配快照的空闲槽，无匹配时优先选空白槽。超出并发的连接在监听队列等待。
- 在上述单卡全驻留配置下，`--batch` 设为 8 或更大时，加载器在每个专家原有的 W2 地址上重排权重和缩放因子，预填充与解码只读这一份。解码时，W1 让相邻输出共享输入，W2 跳过每个值为零的激活对应的权重读取。无需转换模型文件，磁盘格式和显存中的权重精度保持不变。
- 单卡全驻留时，每个模型实例的每个矩阵只保留一种权重布局，所有并发槽共享。在 SM12 上，GDP 打包不受并发槽上限影响。加载时仅在有足够工作空间、打包后更小且逐位还原成功时替换原矩阵。词表筛选用的整数码与余量共同表示精确权重。贪心草稿共用的词表前缀保留 8 位整数码，其余筛选码使用非均匀 5 位编码，候选按原 BF16 权重精算。加载转换和短序列计算可能用到临时工作区。
- HTTP 使用 `Content-Length`，一次连接处理一次请求。文本请求含头部上限 4 MiB，启用视觉后 16 MiB，图片解码限制 1600 万像素。JSON 嵌套上限 64，结构符号计数小于 24000，工具定义最多 64 个，单次回答最多 32 个调用。文本和思考各有 2 MiB 缓冲区，工具累计 1 MiB，响应缓冲区 8 MiB。

## 模型和内存

**混推自动选择主存布局。** 用 `--slots` 或 `--budget-mib` 控制显存占用即可，无需指定 NUMA 模式。冷专家、冷 KV 和映射到主存的词嵌入共用一套分配逻辑，专家计算仍由 GPU 执行。只有一个可用节点、探测失败或系统不允许设置策略时，沿用系统默认分配。CUDA 仍使用连续地址。

- Linux 取进程允许使用的 CPU 节点和内存节点的交集。存在多个可用节点时，在首次访问前为映射区设置页交错，仅为负责主存权重的临时加载线程设置亲和性，保留调用者的线程亲和性和显式内存策略。无需安装 libnuma。
- Windows 在多个可用节点上由临时线程分段首次访问内存，向系统提示首选节点。

```bash
# 显存受限，冷 KV 和暂未驻留专家使用映射主存
./build/fastnano "$MODEL" "检查竞态条件。" --context 524288 --resident 16384 --budget-mib 32768

# 双卡张量并行，主卡 0，另一张卡 1。--tp 接收另一个设备号
./build/fastnano "$MODEL" --device 0 --tp 1 --tp-backend nccl --port 8000 \
  --context 13312 --batch 4 --budget-mib 35512 --mtp 3 --draft-min-p auto

# 两卡依次执行模型的前后两段
./build/fastnano "$MODEL" --device 0 --pipeline 1 --port 8000 --batch 4

# 每张卡独立推理，按连接分发。混推时两个进程共用只读主存专家表
./build/fastnano "$MODEL" --replicas 0,1 --port 8000 --batch 4
```

设备号是 CUDA 可见设备的相对编号。显存用量随槽数、上下文和 MTP 深度变化。单卡 4 槽、每槽 6144 token、关闭前缀缓存和视觉时，普通模式和三步 MTP 的引擎分配实测约 60.0 和 62.2 GiB，另需留出 CUDA 上下文、图和库的空间。单卡和分层模式会检查剩余显存，放不下指定专家容量时自动缩小显存缓存。固定权重、工作区和最小验证批仍需放得下。表中数值为每个副本的配置。

### 迁移已有服务

```bash
# 两张卡做张量并行，4 个槽平分 24576 个 token，每槽常驻 1024 行
./build/fastnano "$MODEL" --port 8000 --tp 0,1 --max_batch 4 --tokens 24576 \
  --kvmem 1024 --mtp 3 --draft_min_p auto --vision 256
# 等价的分层 KV 参数
./build/fastnano "$MODEL" --port 8000 --tp 1 --batch 4 --mtp 3 --draft-min-p auto \
  --kvmem '{"max_tokens":6144,"resident_tokens":1024,"host_mib":"auto","prefill_tokens":4096}' --vision 256
```

- `--tp 0,1` 指定两张卡。单个数字沿用副卡号的含义，主卡为 0 时用 `--tp 1`。`--device cuda:0,1` 创建独立副本，`--device cudapp=0,1` 依次执行两段。保留 `--device 0 --pipeline 1`、`--replicas 0,1` 和 `--tensor-device 1`。
- `--batch` 指每副本的槽数，`--max-batch` 指全部副本合计的槽数，二者只能选一个。总槽数不能少于副本数，除不尽时靠前的副本多分一个。`--tokens` 限制总容量，按槽平分后再取与每槽上下文上限的较小值。槽之间不能转借上下文。
- `--kvmem` 接受正整数或上例的 JSON。只指定驻留量时默认上限为每槽 1,048,576，建议同时指定 `--tokens` 或 `--context`。未设置驻留量时最多常驻 8192 行。`host_mib` 仅限制所有槽的冷 KV 数据，`auto` 不设硬上限。配置时需为主存专家、快照和服务单独留空间。保留原生 `--context` 与 `--resident` 的默认行为。`--resident`、`--host-mib` 不和 `--kvmem` 混用。
- 选项名可使用连字符或下划线。兼容 `--max-context-length`、`--kv-resident`、`--expert-slots`、`--gpu-budget-mib`、`--auto-gpu-memory-limit 20g`、`--prefix-cache true`、`--prefix-cache-l2-bytes`、`--mtp-min-p`、`--reasoning-effort` 和 `--max-new-tokens`。已有客户端如需沿用原服务名，请传 `--model-name`。
- 双副本混推需要 Linux `memfd_create`。父进程在派生子进程前建立匿名文件，子进程为分配在主存的专家注册同一组页。各自独立分配 KV、视觉塔、采样状态和显存专家缓存。每进程日志中的 CPU 数字包含共享页，不能直接相加。服务结束后共享页随映射释放。

### 内存参数

| 参数 | 用途 |
|---|---|
| `--readers 24` | 1 至 64 个并行读取线程。主存专家直接读入最终映射位置。GPU 路径每线程最多使用两块锁页中转区，按当前设备队列中最大的读取任务分配，每块上限 8 MiB，异步 DMA 写到最终矩阵或对应 TP 分片。加载完成后回收中转区。 |
| `--context 8192` | 每槽最大长度，上限 1048576。输入长度加输出长度减一不能超过该值。CLI 默认生成上限为 2048，HTTP 可在请求中设置。 |
| `--resident 0` | 0 表示 KV 全驻留。正数指定驻显存的前缀长度。目标模型每个位置占 8 KiB KV 和 2 KiB 常驻索引。草稿 KV 和索引全驻留。 |
| `--host-mib` | 所有槽的冷 KV 预算。主存专家、快照和 HTTP 缓冲区单独计费。 |
| `--slots 512` | 专家槽上限，最少 10。单副本混推无法借到全驻留时，仅为显存基础槽以外的专家分配主存。借页可到 512 槽时保留完整的 44.625 GiB 主存表，用于恢复原始槽号。多个独立副本共享仍需换页的整层专家。需要足够的可锁页主存。 |
| `--budget-mib 0` | 正数限制每张卡的规划预算，预算内扣除固定权重、工作区和至少 1 GiB 余量。物理空闲显存还要覆盖通信和按图数量估算的开销。视觉单独分配。驱动、图、第三方库等可能导致进程总占用高于数字。 |
| `--prefill 4096` | 每路分块上限，64 至 4096 的 64 倍数。单卡全驻留默认分块下，按显存余量为合批预留最多 16384 行工作区。显存受限时优先保住可达到的全驻留状态和 MTP 验证宽度，再选择尽可能大的分块。手动减少专家容量或设置预算的分层推理使用 64 行分块。分块和投影形状变化可能改变浮点舍入及生成结果。SM120 系列在满足容量和形状条件时自动使用 MXFP8 稠密投影。 |
| `--prefix` / `--no-prefix` | 服务默认开启，CLI 默认关闭。每槽保留一次 64 token 对齐的状态快照。MTP 还核对下一 token。 |
| `--records 8 --prefix-mib 512` | 服务默认的跨槽主存 LRU 快照上限。任一为 0 仅保留槽内快照。重复请求的命中量见用量中的 `cached_tokens`。不同副本独立。每阶段预算不超过 512 MiB 时优先使用页锁定主存，申请失败或超过该值时使用普通主存。 |
| `--mtp 0` | 支持 1 至 3 步。每轮先起草，再验证和回滚。采样按 min(1,p/q) 接受，首次拒绝后按正残差补采。 |
| `--draft-min-p 0` | 0 固定步数，正值按置信度截短，`auto` 根据并发、接受和耗时调整，可切回普通合批。单卡或双卡 P2P 的贪心生成可先试 `--mtp 3 --draft-min-p auto`。 |
| `--tp-backend auto` | 双向可访问时走 P2P，否则走 NCCL。可强制 `p2p` 或 `nccl`。词表头按行分片。每个专家的两次投影在同一卡上执行，两卡按各自剩余显存分配完整专家。借用的 KV 页始终留在主卡。SM75 双卡 P2P 且副卡空间足够时还会分摊部分稠密投影。 |
| `--pipeline` / `--replicas` | 分层按 20 + 20 块执行，与 TP、MTP 互斥。多副本使用独立进程和 SO_REUSEPORT，每个副本各有 `--batch` 个槽，不能与 TP 或分层组合。 |

**混推与双卡调度**　默认专家槽上限下，显存紧张时会尝试无损压缩词表头、GDP 投影和稠密 FFN 权重。词表头和 GDP 用补充位无损表示超出编码范围的块。加载时逐位校验打包的矩阵，校验失败就保留 BF16。单卡按批次换入专家，并用预分配的工作区重叠计算与传输。双卡 P2P 有足够工作区时，预热会比较整批执行与分开执行命中、换入专家的耗时，再为 Decode 和 MTP 验证选择调度方式。Prefill 根据前缀长度、专家换入和可用工作区决定是否让副卡分担稀疏注意力或索引筛选。这些优化无需额外开关。

**动态 MTP** 单卡全驻留并行解码时，自动贪心模式对 2 至 6 路分别选择草稿长度，7 至 64 路在支持整数词表索引且 KV 全驻留时，根据实测的每 token 耗时选择普通或推测解码。推测时每路起草 1 个 token，按置信度和已接受数量分配验证名额，7 至 14 路最多 8 个，15 至 24 路最多 12 个，25 至 48 路最多 16 个。工作区能容纳 96 行时，49 至 63 路将请求和草稿合并为 80 行，64 路验证 32 个草稿，共 96 行。工作区不足时，49 路起直接解码。其他配置根据实际耗时和提交量调整。单卡与双向 P2P 的自动模式使用前 32768 个词和最近 4096 个 token 中的其他词，有整数索引的单卡贪心模式将前者扩大到 49152。目标模型按完整的 262144 词表验证，采样使用实际草稿概率。固定宽度、正阈值和 NCCL 仍使用完整草稿词表。

**弹性专家借页**与常驻 KV 共用一个分配。所有槽当前最深位置决定可借空间，写入前先收回本轮需要的 KV，包括 MTP 验证行。可用容量达到每层 512 个专家时切到全驻留路径。释放槽后，如果有主存快照，运行时可归还该槽的全部 KV。容量不足一个完整槽或已全驻留时不会借页。

## 预热和分配约束

`open()` 规划权重、KV、草稿、采样和快照，`warm()` 建立矩阵计划、通信和常用图，`seal()` 标记预热完成。CLI 与服务自动执行以上步骤，正常停机时调用 `unseal()`。以下分配拦截和独立审计适用于 Linux，拦截覆盖进程内所有线程。没有环境变量或 CLI 开关可在运行中放行分配。预分配缓冲区内移动数据或改变有效长度不会向系统申请新内存。

- Linux/glibc 动态符号拦截覆盖公开的 malloc、calloc、realloc、对齐分配等，以及通过这些入口执行的 C++ new。按调用地址识别驱动的 libcuda 和 libnvidia 系列模块。工程直接链接的 CUDA 分配和主机注册接口还会经过链接器拦截。违规在调用前记录操作和模块并以 **86** 退出，禁止临时解除限制或回退到动态申请。
- 独立的 `test_device` 用 CUPTI 在真实推理中检查共享库向驱动提交的分配、地址预留和主存注册等调用。此测试与主机拦截分开运行，因为 CUPTI 自身会在图回放时分配。正式程序不链接 CUPTI。
- 以上约束针对可拦截的入口，不能观察 glibc 私有符号、直接系统调用、自定义内存池内部或驱动内部的一切行为。首次触页和显存常驻变化也可能改变外部监控数值。接入其他库、换驱动后请重跑两组检查。

## 迭代与验收

```bash
# 平时只构建需要的目标
ninja -C build -j8 fastnano
# 快速迭代，示例为 2080 Ti，其他显卡请替换 75
cmake -S . -B build-dev -G Ninja -DFASTNANO_ARCH=75 -DFASTNANO_QUICK=ON -DBUILD_TESTING=OFF
# 改稀疏注意力、分组专家或 SM7x 投影时，先跑独立算子测试
ninja -C build-dev -j8 fastnano_micro && ./build-dev/fastnano_micro
# 改加载、调度或服务时，直接构建应用
ninja -C build-dev -j8 fastnano
# 无权重测试，含草稿行数和回滚容量检查
ninja -C build -j8
ctest --test-dir build --output-on-failure
# 实权重测试，双卡变体需要能看到设备 0 和 1
for mode in plain packed mtp many cold pipe tp nccl hybrid elastic tp-elastic p2p-elastic append hybrid-append tp-append tp-short; do
  ./build/test_runtime "$MODEL" "$mode" || break
  if [ -x ./build/test_device ]; then
    ./build/test_device "$MODEL" "$mode" || break
  fi
done
```

`fastnano_micro` 只构建所需的算子、分配检查和单卡测试程序，使用合成输入，无需加载模型。`FASTNANO_QUICK=ON` 将 Release 构建中 CUDA 文件的主机端优化降到 `-O0`，保留设备端优化。正式测速请用单独的默认 Release 构建和实际权重。

`test_device` 和 `test_driver_guard` 仅在 Linux 上且 CMake 找到 CUDA::cupti 时生成。`elastic`、`tp-elastic`（NCCL）和 `p2p-elastic`（P2P）在大显存设备上用规划预算验证跨过 512 槽边界。对应的 `-small` 用例以每卡 22 GiB 规划预算验证部分驻留时的借还及跨槽重放。切换架构时使用 `-DFASTNANO_ARCH=...` 指定一个编译器支持的目标。

`test_mapped` 用 CUDA 核函数跨多个注册区间读写主存。Linux 双节点机器上可另跑 `./build/test_mapped 2` 检查交错节点数，并用 `taskset -c 0 ./build/test_mapped 0` 检查仅允许一个 CPU 时使用默认策略，CPU 编号请换成进程可用的编号。

`test_loader` 用合成权重检查连续读取、字段间隔、乱序、跨分片和错误类型。`test_kernels` 在单卡上检查图回放只复制有效前缀。`tp-short` 在双卡 P2P 下用 1088 个位置、1024 行分块比较直接执行与图回放的全部 logits。
`hybrid-append` 使用单卡 24 GiB 规划预算和 128K 上下文上限。`tp-append` 使用双卡 P2P 和 512K 上限。二者只将前 128 个位置的 KV 常驻显存，使用最长 8195 token 的输入检查跨分块追加、取消、恢复及 logits 一致性。

- [C++ 接口和源码导读](docs/development.md)
- [授权与来源](NOTICE)
