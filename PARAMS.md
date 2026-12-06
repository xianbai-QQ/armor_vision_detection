# 参数文件（YAML）

把写死在代码里的可调项搬到 `config/params.yaml`，**改参数只改文本，不用重新编译**。

## 一、为什么要有它

原来的状态：

| 参数 | 原来在哪 | 改一次要做什么 |
| --- | --- | --- |
| 检测阈值（HSV、面积、长宽比、配对条件…） | `DetectorParams` 的默认值 | 改代码 + 重新编译 |
| 装甲板真实尺寸 0.135 × 0.056 | `ArmorModel` 的默认值 | 改代码 + 重新编译 |
| 相机内参 | `CameraIntrinsics::FromTaskDoc()` | 改代码 + 重新编译 |
| 可疑阈值 5 px、验证图间隔 350 帧 | `PoseRunOptions` 的默认值 | 改代码 + 重新编译 |

现在这些都能在 `config/params.yaml` 里改，运行时读取。

## 二、依赖与编译

依赖 **yaml-cpp**：

```bash
sudo apt install libyaml-cpp-dev
cmake -S . -B build && cmake --build build -j8
```

`CMakeLists.txt` 里是 `find_package(yaml-cpp REQUIRED)`，找不到会直接停下。

## 三、用法与优先级

```bash
./build/armor_vision_detect --config config/params.yaml
./build/armor_vision_detect --config config/params.yaml --max-frames 100   # 命令行覆盖
```

**优先级：命令行 > 参数文件 > 代码默认值。**

- `--config` 出现时，程序先把 YAML 读进来，把它当作“默认值”；
- 然后正常的命令行解析会覆盖这些默认值；
- 没写 `--config` 时行为与以前完全一致（回归测试见第六节）。

命令行能覆盖的有：`--image/--video/--validate`、`--calib`、`--detector`、`--out`、`--csv`、
`--snapshots`、`--md`、`--codec`、`--max-frames`。

注意 `--calib` / `--detector` 的优先级是**显式优先**：文件里写了 `camera` 内参，但命令行给了
`--calib params`，则用 `--calib`。

## 四、文件结构

| 段 | 内容 | 关键点 |
| --- | --- | --- |
| `run` | `mode` / `input` / `max_frames` | `mode` 只接受 `image`、`video`、`validate` |
| `camera` | `calib` 或直接给 `fx,fy,cx,cy,width,height`（+可选 `k1,k2,p1,p2,k3`） | **给内参就必须写全**，不做部分覆盖 |
| `model` | `width` / `height`（米） | 整条链路唯一的尺度来源 |
| `detector` | `preset` + 17 个阈值 | `preset` 决定基准，写了的字段再逐项覆盖 |
| `output` | `video` / `csv` / `snapshots` / `md` / `codecs` | `codecs` 是列表，依次尝试 |
| `pnp` | `suspicious_reproj_px` | 超过就标“可疑”（画面变橙） |
| `snapshot` | `min_gap` / `max_snapshots` | 验证图节流 |

`detector.preset` 的两套基准：

| preset | 含义 | 与另一套的差别 |
| --- | --- | --- |
| `video`（默认） | 暗光视频放宽版 | `S 100→50`、`V 150→80`、面积下限 `100→40` |
| `default` | 第一阶段静态图阈值 | 上面三项保持原值 |

## 五、启动时发生了什么

```
main()
 ├─ 预扫 argv，只找 --config 的值
 ├─ LoadParamFile(path)      → 读 YAML、类型校验、收集“未知字段”警告
 ├─ ApplyParamFile(...)      → 把文件里的运行项灌进 CommandLine（当默认值）
 ├─ ParseArgs(argv)          → 命令行覆盖
 └─ 按 mode 分派
     ├─ image    → 用 YAML 的 detector 参数（没给就用代码默认）
     ├─ video    → camera/model/detector/pnp/snapshot/codecs 优先取 YAML
     └─ validate → 同上
```

## 六、错误处理规则

| 情况 | 行为 | 例子 |
| --- | --- | --- |
| 文件不存在 / 读不了 | **报错退出**（返回 -1） | `读取参数文件失败：nope.yaml` |
| YAML 语法错 | **报错退出**，带行号 | `error at line 3, column 1: ...` |
| 字段类型不对 | **报错退出** | 把 `width: 0.135` 写成 `width: [a]` |
| 必填字段缺失 | **报错退出** | `camera` 只写了 `fx` → 提示缺少 `fy` |
| 值不合法 | **报错退出** | `mode: foo`、`target_color: yellow` |
| 未知字段 | **只警告**，继续跑 | `model 下有未知字段：widht` |

“未知字段只警告”是为了方便留注释掉的草稿；但警告会打印出来，防止把 `width` 拼成 `widht`
之后静默使用默认值、调半天没效果。

## 七、YAML 语法速查（最容易错的五条）

1. **缩进用空格，不能用 Tab**；同一层级的键必须对齐。
2. **冒号后面要有一个空格**：`width: 0.135` 合法，`width:0.135` 会被当成一个字符串。
3. **列表两种写法**：`[H264, XVID]`（行内）或每行 `- H264`。
4. **注释用 `#`**，`#` 之后到行尾都被忽略。
5. **字符串一般不用引号**，但值里含 `:` 或 `#` 时必须加引号，例如 `input: "a:b.mp4"`。

## 八、想新增一个参数（三步）

以“新增 `max_armors_per_frame`”为例：

1. **加字段**：在 `include/config.h` 的 `ParamFile` 里加成员和默认值；
2. **读取**：在 `src/config.cpp` 对应的 `ReadXxx()` 里加一行 `ReadIf(node, "键名", &out->字段)`，
   并把键名加进那一处的 `CheckKnownKeys` 列表；
3. **使用**：在 `src/main.cpp` 的 `RunVideoMode` / `RunValidateMode` 里把它填进
   `PoseRunOptions` / `ValidationOptions`。

如果这个参数是“检测阈值”级别、每帧都要用，那就该加到 `DetectorParams` 里，然后只做第 2 步的
`ReadDetector` 分支即可。

## 九、实测验证

| 验证项 | 结果 |
| --- | --- |
| YAML 复刻默认参数 vs 纯命令行 | 30 帧 CSV **逐字节一致** |
| 只把 `model.width` 0.135 → 0.150（不改代码） | 第 0 帧 `tz` 从 2.666 m 变为 2.931 m（×1.11，符合 `tz ∝ 宽度`） |
| 文件不存在 / 语法错 / 内参只给一半 | 均报错退出，提示可读 |
| 键名拼写错误 | 打印 `model 下有未知字段：widht` 并继续 |
