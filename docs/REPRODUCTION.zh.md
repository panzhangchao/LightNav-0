# LightNav-0 复现记录（本机实测）

记录 2026-12-10 在本机完成的两条复现路径：**自己拍的走廊视频** 和 **MuJoCo 仿真**。
配套的上游文档见 [GETTING_STARTED.md](GETTING_STARTED.md)、[PROTOCOL.md](PROTOCOL.md)、[VISUALIZATION.md](VISUALIZATION.md)。

## 0. 环境与硬件

| 项 | 值 |
| --- | --- |
| 模型主机 | 笔记本，RTX 5070 Laptop **12 GB**，驱动 595.112.07，CUDA 13.2 |
| Python | conda 环境 `lightnav`，Python 3.11 |
| vLLM | **0.19.1**（仓库强制 pin，不要升级） |
| 权重 | `checkpoints/LightNav-0`，磁盘 9.1 GB |
| 仿真主机 | 台式机 `172.16.173.20`，RTX 4060 8 GB（只跑 MuJoCo，不跑模型） |
| 网络 | 笔记本 `172.16.163.30:8050` ← 台式机经局域网连接 |

安装：

```bash
conda create -n lightnav python=3.11 -y && conda activate lightnav
git clone https://github.com/lightorigins/LightNav-0.git && cd LightNav-0
pip install -e ".[vllm,video]"
hf download LightOriginsHQ/LightNav-0 --local-dir checkpoints/LightNav-0
```

## 1. 12 GB 显存的关键参数

默认配置在这张卡上跑不起来。实测有效的三组开关：

| 环境变量 / 参数 | 作用 |
| --- | --- |
| `VLN_KV_CACHE_GIB=0.4` | KV cache 默认下限 2 GiB，改成 0.4 GiB（单序列 2560 token 只需约 0.4） |
| `VLN_VLLM_ENFORCE_EAGER=1` | 关掉 torch.compile + CUDA Graph，省掉编译预热期的临时显存 |
| `--quantization fp8_llm_only` | LLM 转 fp8，ViT 保持 bf16。权重 **8.57 GiB → 5.27 GiB** |

`--gpu_memory_utilization` 只做启动门槛检查；设了 `VLN_KV_CACHE_GIB` 后不参与实际分配，桌面占用多时给 `0.75`。

> 未开 fp8 时的失败路径（供对照）：权重 8.57 GiB 加载成功，随后在 `flashinfer_autotune` / MLP 激活处 OOM，差 48~90 MiB。

## 2. 路径一：单段视频离线预测

不启动服务，直接把整段视频当一次历史窗口推理。适���快速验证模型能不能出合理轨迹。

```bash
conda activate lightnav && cd ~/RBS/LightNav/LightNav-0
lightnav-predict --model_path checkpoints/LightNav-0 --backend vllm_local --task vln \
    --video clip.mp4 --fps 4 --gpu_memory_utilization 0.75 \
    --instruction "walk along the corridor to the end and stop"
```

实测（走廊视频 30 fps、`--fps 4` 抽帧后 52 帧）：

```
waypoints (H,3) : forward_m, lateral_m(+=left), yaw_rad(+=ccw)
[[0.1502 -0. -0. ] [0.3003 -0. -0. ] ... [1.502 0. 0.]]
```

- 10 个路点全部沿 +forward 均匀递增，lateral / yaw ≈ 0。
- **注意**：`--predict_every` 默认 0，只对整段末尾做**一次**预测，等价于"视频结束时该怎么走"，所以看不到中途的转弯。要看逐帧转向必须走下面的服务路径。
- 输出里的 `first-step velocity cmd` 是 `linear_velocity=-0.52`，方向与 `forward=+0.15` 相反，这个符号转换看着不对，未深究，不要直接拿来下发。

## 3. 路径二：流式推理 + 录制 + 渲染（推荐）

这是官方部署形态：服务端持有模型，客户端逐帧发 JPEG、收路点。

### 3.1 起服务

```bash
conda activate lightnav && cd ~/RBS/LightNav/LightNav-0
VLN_KV_CACHE_GIB=0.4 VLN_VLLM_ENFORCE_EAGER=1 PYTORCH_ALLOC_CONF=expandable_segments:True \
PORT=8050 lightnav-serve --task vln --model_path checkpoints/LightNav-0 \
    --backend vllm_local --gpu_memory_utilization 0.75 \
    --quantization fp8_llm_only --record_dir output/episodes
```

等日志出现 `server listening on 0.0.0.0:8050` 和 `READY ... task=vln`。
`--task vln` 是指令跟随；`tracking` 是跟人，别用错。`--record_dir` 打开录制。

### 3.2 喂视频

```bash
lightnav-ws-client --server ws://localhost:8050 --video clip.mp4 --fps 4 \
    --instruction "walk along the corridor to the end and stop"
```

每帧一行输出：`wp0=[forward, lateral, yaw]`、`vel=...`、`stop=`、`visible=`、`raw=`。
实测 52 帧全部返回，单帧 **136~276 ms**（约 3.8 fps）；LLM 段随历史窗口填充从约 115 ms 涨到约 225 ms 后趋于稳定。走廊两个转弯处出现了 yaw ≈ ±0.31 rad 的转向，末尾 `seq 48` 输出 `stop=True`。

### 3.3 渲染成带轨迹叠加的 mp4

```bash
lightnav-render output/episodes
```

产物（本机已生成，可直接播放）：

```
output/episodes/run_20261210_114147/example_b5fababd/episode_000/traj_pointing.mp4
output/episodes/run_20261210_114655/example_922f7d89/episode_000/traj_pointing.mp4
```

每个 episode：52 张 `image_*.jpg` + `actions.jsonl` + `manifest.json` + `traj_pointing.mp4`（720×1280@10fps，131 帧）。

播放：

```bash
xdg-open output/episodes/run_20261210_114655/example_922f7d89/episode_000/traj_pointing.mp4
```

### 3.4 录制参数

录制时的相机内参来自 `--cam_hfov_deg`（默认 90）、`--cam_height`（默认 0.5 m）、`--traj_forward_offset`（默认 auto）。
如果叠加的轨迹看起来"贴地太近/太远"，调这三个值再重录，见 [VISUALIZATION.md](VISUALIZATION.md)。

## 4. 路径三：MuJoCo 仿真（无机器人，无 GPU 需求）

**放在另一台机器上跑**，笔记本只保留服务端。两边同一局域网即可。

台式机（`172.16.173.20`）上：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/lightorigins/LightNav-0.git && cd LightNav-0/mujoco_demo
./run.sh --vln-server ws://172.16.163.30:8050
```

浏览器开 <http://127.0.0.1:8088>，输入指令，点 **Start VLN**。

判据（页面能打开不算成功 —— 没连上服务时照样能用 WASD 手动开车）：

- 控制台 **LATENCY** 非零
- **WAYPOINTS** 计数持续增加
- 蓝色路点轨迹跑在机器人前方
- 状态行 `RUNNING · MPC tracking the VLN path`

注意：

- `--task vln`，不要用 `tracking`。
- 启动前不要在同一个终端 `source` 任何 ROS 工作区，`PYTHONPATH` 会污染 uv 的虚拟环境。
- 想在笔记本浏览器看画面，给 `run.sh` 加 `--host 0.0.0.0`。

> 本机只验证了台式机能施工装 uv、能连到服务端；仿真画面本身在台式机上，未在笔记本留证。

## 5. 踩过的坑

| 现象 | 原因 / 解法 |
| --- | --- |
| `CUDA out of memory`，差几十 MB | 见第 1 节三个开关；关掉桌面浏览器/远程桌面能多腾 1~2 GiB |
| `code` 命令启动 VS Code 无反应 | 压缩包装在用户目录，`chrome-sandbox` 无 SUID 位。改装官方 `.deb` 并删掉 `~/.local/opt/visual-studio-code` |
| `lightnav-ws-client: command not found` | 忘了 `conda activate lightnav`（提示符是 `(base)`） |
| 客户端连不上 `Connection refused` | 服务端已被 `Ctrl+C` 停掉；或 `nc -vz <ip> 8050` 不通要查 `ufw` |
| RealSense 相机在 `v4l2-ctl --list-devices` 里看不到 | 它被归到了 ASUS 条目下；彩色流实际是 `/dev/video8`（YUYV 640×480，深度 `video4`，红外 `video6`） |
| `cv2.imshow` 报 `function is not implemented` | `lightnav` 环境装的是 `opencv-python-headless`，无 GUI。**不要**为了看画面去动这个环境，用 `ffplay -f v4l2 -input_format yuyv422 -video_size 640x480 /dev/video8` |

## 6. 输出语义备忘

`actions.actions[i]` 每行 = `[forward_m, lateral_m (+=left), yaw_rad (+=ccw)]`，相对**拍照时刻**的机器人位姿，H=10 个路点累积。`stop=true` 表示全零路点。

转速度时参考客户端做归一化：`vx = clip(fwd/0.375)`、`vy = clip(lat/0.25)`、`vyaw = clip(yaw/(pi/20))`。
