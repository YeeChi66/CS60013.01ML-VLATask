# 拓展实验：具身 Agent 层级规划

本实验不属于 B 类必做内容，B-SimplerScore 仍以 `results/b_formal/` 为准。这里不训练任何参数：下层执行器是已有的 Base（`openvla/openvla-7b`）或 Final（v3 LoRA），上层规划器只决定每一步发给 OpenVLA 的指令。

## 问题

正式评测中 v3 在 T1 上有 4 次抓到勺子，但放置成功 0 次。我们想知道：在 v3 之上加一个“抓取 → 放置 → 松开”的层级规划器，能否提高抓到之后的放置成功率。

## 设置

| 设置 | 下层 | 规划器 | 规划器能看到什么 |
|---|---|---|---|
| S0 | Base | flat | 无（原始指令） |
| S1 | v3 | flat | 无（原始指令），即 B 类 Final 的做法 |
| S2 | v3 | oracle | 仿真内部状态：`is_src_obj_grasped`、`src_on_target`、物体与目标的 xy 距离 |
| S3 | v3 | vlm | 只看相机图像，由 Qwen2.5-VL 回答 A/B/C/D |
| S4、S5（可选） | Base | vlm / oracle | 同上 |

状态机：每 `--plan-every` 步（默认 5 步，即 1 秒）判断一次场景。

- A 没夹住物体 → 抓取子指令（若之前已在放置或松开阶段，记一次重抓）
- B 夹住了但不在目标上方 → 放置子指令
- C 夹住且在目标上方 → 松开子指令（`--no-release` 时仍为放置）
- D 物体已在目标上 → 保持当前阶段，等环境判定成功

S2 是上限参照：真实机器人读不到仿真内部状态。S3 每次判断都会和同一时刻的仿真状态对照，`label_agreement` 就是 VLM 判断准确率。

## 固定条件

与 B 类正式评测相同：SimplerEnv `eddb569`，5 Hz，每回合最多 60 步，Lanczos 缩放到 256×256，欧拉角转轴角，夹爪 0.5 阈值，贪心解码，成功以环境原生 `success` 为准，异常和超时记失败。规划器的调用不额外占用控制步数。

## 种子隔离

| 用途 | 文件 | 种子 |
|---|---|---|
| 开发：子指令探测、阈值、VLM 提示词 | `config/eval_states_b.json` | 1100–1109，2200–2209 |
| B 类正式（不用于本实验） | `config/eval_states_b_formal.json` | 1110–1119，2210–2219 |
| 本实验正式 | `config/eval_states_agent_formal.json` | 1120–1139，2220–2239 |

B 类正式种子上的失败视频启发了这个实验，所以本实验另取一组没用过的种子，并在新种子上重跑 S0、S1。

## 运行

```bash
# 1. 开发种子上探测子指令（只用 v3 服务）
bash scripts/run_agent_probe.sh
#    读 results/agent_dev/results.md，每个阶段选一条措辞写进 config/agent_plans.json，然后冻结

# 2. 另开一个环境启动 VLM（OpenVLA 环境的 transformers 版本太旧）
conda activate vlm
CUDA_VISIBLE_DEVICES=1 python scripts/serve_vlm.py --model Qwen/Qwen2.5-VL-7B-Instruct --port 8001

# 3. 正式评测，每个设置每任务 20 次
bash scripts/run_agent_formal.sh
#    只跑 S0-S2：SKIP_VLM=1 bash scripts/run_agent_formal.sh
#    加上 Base + 规划器：WITH_BASE_AGENT=1 bash scripts/run_agent_formal.sh
#    松开阶段用脚本动作：RELEASE_ARGS="--release-mode primitive" bash scripts/run_agent_formal.sh
```

用托管 API 代替本地 VLM 时，设置 `VLM_BASE_URL`、`VLM_MODEL`、`VLM_API_KEY` 三个环境变量即可。API key 只从环境变量读取，不写进命令行和日志。

## 输出

每个设置一个目录 `results/agent_formal/<setting>/`：

- `episodes.csv`：逐 episode 结果，含 `ever_grasped`、`first_grasp_step`、`regrasps`、`label_agreement`、VLM 调用与延迟
- `steps/<task>_seed_<seed>.jsonl`：逐步记录阶段、子指令、VLM 原始回答、仿真真值标签
- `*.mp4`：视频
- `results/agent_formal/results.md`：汇总表，含 Wilson 95% 区间和相对 S1 的 Fisher 精确检验 p 值

## 报告中需要注明

- 层级规划是推理时拓展，没有更新参数，不计入 B-SimplerScore。
- `--release-mode primitive` 是手写技能（原地张开夹爪），用了就要说明。
- 每个设置每任务 20 次，差 1–2 次不能认定为稳定提升。
