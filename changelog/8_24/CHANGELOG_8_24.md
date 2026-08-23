# 更新日志 / Changelog

> English milestone report: [`CHANGELOG_en_8_24.md`](CHANGELOG_en_8_24.md)

## 2026-08-24 — M2 W1 收口、M3 数据通路、M6/M7 验证回路

上一版（8-19）的结论是：符号后端可测，真实几何未验证，因为本机没有 FreeCAD。本版先把这个前提消除——安装 FreeCAD 1.1.1 并把它定为**必需**开发环境——然后发现符号后端通过的东西，真实内核并不通过。本版大部分内容是这次对照的结果。

测试从 20 项增加到 455 项。CI（无 FreeCAD）为 181 passed / 15 skipped。

## 1. 开发环境：从"暂不可测"到"可测且已测"

- 安装 FreeCAD 1.1.1（OCCT B-rep 内核）。venv **必须**用 FreeCAD 自带的 Python 3.11 建立，并写入 `freecad.pth`；用系统 Python 建的 venv 无法 `import FreeCAD`。
- 引入 ruff（line-length 110）、编辑即格式化的 hook、GitHub Actions CI。
- CI 上没有 FreeCAD，因此需要内核的测试用 `skipif` 跳过。**不跳过**的是不需要内核的部分，例如接口契约测试——那恰好是最初漏掉缺陷的地方。

### 缺陷 #25：`import Part` 早于 `import FreeCAD` 会导致段错误

pytest 在收集阶段直接被 SIGSEGV 杀掉，没有任何输出，看上去像"测试卡住"。原因是 Part 模块在 FreeCAD 初始化之前加载。现在有一条测试专门钉住这个导入顺序。

## 2. Gate 0：编译出的实体与 DSL 不一致

安装 FreeCAD 后的第一件事是把 DSL 的算例和真实体积对照，随即发现七个缺陷。它们有一个共同形态：**内核接受了无意义的输入，并返回了看起来合理的结果**。

| 缺陷 | 现象 | 修复 |
|---|---|---|
| #3 #4 | sketch 的 `plane` 被丢弃，实体总是建在 XY 上 | 应用 placement，实体与 DSL 一致 |
| #5 #7 | `finish()` 只返回最后一个特征，不融合整个模型 | 融合全部特征；后端按程序重置 |
| #6 #8 | 匿名特征名会碰撞；尺寸不校验（负长度 extrude 能建出"实体"，`.Volume` 事后才报错） | 名字防碰撞；尺寸先校验后建模 |
| #9 | 每个后端泄漏一个 FreeCAD 文档 | 显式释放，支持 `with` |

结论写进了 `CLAUDE.md`：内核的"成功"不等于"正确"，每一个语义前提都要我们自己检查。

## 3. M2 W1：`grammar.md` §4 的每一个操作都能建模

按 issue 逐个实现，每一步都用真实几何回归：

- **#10** 派生角色对几何求解（`dsl/roles.py`）+ `pocket`。`body.face_top` 是一个**几何查询**，不是面索引——这是应对拓扑命名问题的做法。
- **#11** `fillet` / `chamfer` 作用在求解出的边角色上。
- **#12** `pattern` / `mirror`，带实例引用。绕自身轴阵列会得到重合副本，内核不报错，因此单独加了检查。
- **#13** 特征历史重建，`edit` 与 `replace` 由此可用。
- 最后补齐 `revolve`、`groove`、`constraint`。绕草图平面法线旋转会得到体积为 0 的**合法**实体，同样需要我们自己拦。

`grammar.md` §3 的示例现已真实跑通：

```text
sk1   = sketch(plane=XY, circle=[center=origin, r=20]);
body  = extrude(profile=sk1, length=200);
hole1 = pocket(on=body.face_top, circle=[center=body.axis, r=6], depth=180);
edge1 = fillet(on=body.edge_top, radius=2);

→ volume 230829.7 mm³   faces 7   valid True   closed True
```

体积可以逐项对上：轴 π·20²·200 = 251327.4，减去孔 π·6²·180 = 20357.5 得 230969.9；`edge_top` 解析出两条上边（外圆周 125.7 mm 与孔口 37.7 mm），r=2 圆角按 (1−π/4)·r² 计得 0.858 × 163.4 = 140.2 mm³，正好补上差额。

### 缺陷：`groove` 切错了面，而体积完全正确

`groove` 被指定切上表面，实际切了下表面。**体积一分不差**，所有数值测试通过。这个缺陷只有渲染出来才看得见。原因是 `owner, _ = self._target_face(...)` 丢弃了面本身；第一次修复改用旋转轴，只在 `face_top` 正确，镜像的 `face_bottom` 测试把它抓了出来；最终按面的外法线定位。

## 4. M3：数据合成的过滤器就是产品

`data/synth/synthesize.py` 实现三种编辑变换（圆柱→棱柱、圆角↔倒角、孔阵列变更）。关键在 `verify_pair()`：合成对必须经过**真实内核**校验才算数据，而不是计划里写的桩。

IoU 用 OCCT 的 `common()` / `fuse()` 精确布尔计算，不做体素化——体素化的误差会掩盖正要检测的偏差。

同时落地了训练数据的提示通路：`editor/prompt.py`、`data/synth/instructions.py`、`data/synth/examples.py`、`docs/prompt-template.md`。信封用 `<<<EDIT>>>` / `<<<END>>>`（`<` 不可能出现在 DSL 程序里），抽取刻意不容错——截断必须报错，不能当成一个更短的程序。

## 5. M6 / M7：四重验证回路，其中两级诚实缺席

```mermaid
flowchart LR
    DSL[编辑后的 DSL] --> K[kernel<br/>可建、B-rep 有效]
    K --> R[rules<br/>壁厚、孔边距、尺寸]
    R --> V[visual<br/>StageUnavailable]
    V --> T[type_check<br/>StageUnavailable]
    T --> D{verdict}
    D -->|PASS| OK[resolved]
    D -->|NOT_RUN| PART[resolved 但非 fully_verified]
    D -->|FAIL| REP[repair ×3 → 移交人工]
```

本版最重要的设计约束：**缺席是一种具名状态，不是一个洞**。

- `StageUnavailable`、`ModelUnavailable`、`Verdict.NOT_RUN` 各自具名。
- `resolved`（没有发现问题）与 `fully_verified`（四级全部真正跑过）是两个字段，不能互相冒充。
- VLM 与零件分类器都不在离线内网环境中，所以 visual 与 type_check 报告"未运行"，既不判过也不判不过。把它们记为通过，等于让缺席的能力替我们背书。

### 缺陷：仓库在调用一个不存在的方法

`verify/repair.py` 调用 `model.repair(...)`，而 `EditModel` 只有 `generate(...)`。之所以从没报错，是因为唯一实现 `repair` 的是测试文件里的两个假对象——验证回路依赖的接口，是被它自己的测试替身**偶然定义**的。

修复方式是给出 `EditBackend` Protocol（恰好两个方法，因为调用点恰好两处）与 `require_backend()`，在边界处具名报错，而不是在回路深处抛 `AttributeError`。

## 6. 装配实验：声明、几何、放置

`assembly/mates.py` 判断两个**声明**是否相容，并且它自己说明：它无法判断几何是否实现了这些声明。本版从另一侧补上——编译真实零件、测量、放置成螺栓接头、再与声明对照。

实验对象是两块 60×60×12 板、M8 螺栓与 M8 螺母，分别构造为"装得上""声明说谎""几何干涉"三种情形。四层检查，任何一层都不能被其他层替代：

| 情形 | 只有哪一层能发现 |
|---|---|
| 声明之间就不相容 | 纸面检查，不需要内核 |
| 声明相容，实体不符（7.9 mm 轴声明为 M8） | 测量 |
| 都没问题，零件相撞 | 干涉 |
| 什么都不撞，但也什么都没装上 | 同轴 + 啮合 |

最后一行是发现，不是设计。第一次渲染时螺母挂在板子外面：螺母是角点定位的方块，孔在 (6.5, 6.5)，用与螺栓相同的向量平移会偏离接头轴线 9.19 mm。而**干涉报告为 0.0**——因为一个什么都没碰到的零件，自然不与任何东西重叠。**干涉为零不是装配成立的证据。**

第二个发现同理：同轴且不干涉之后，螺母仍然悬在板面上方 2 mm，而 `check_grip` 通过——因为 grip 是长度的算术，不涉及零件最终在哪里。`axial_engagement` 测量放置**实际达成**的啮合：那个摆法是 0.00 mm，正确摆法是 6.50 mm。

`MeasurementError`（没能看）与 `DeclarationMismatch`（看了且不符）是两个类，理由与 `StageUnavailable` 相同。

## 7. 方法论：三次差点被骗

1. **陈旧字节码**。变异测试把 `max` 改成 `min`（等长、同一秒内），恢复后运行的仍是变异过的字节码，看起来完全像 `resolve_face` 的真实缺陷。此后一律 `PYTHONDONTWRITEBYTECODE=1`。
2. **`git stash push` 语法不被旧版 git 接受**，变异实际上跑在未修改的代码上，结论无意义。改用 `git checkout <file>`。
3. **正确的数字配上错误的几何**：被丢弃的 `plane`、坐在原点的 `groove`、偏离轴线却干涉为 0 的螺母。这三个都不是数值测试能发现的。

因此本版给项目页补了操作图库（§05），并在装配实验里写明：matplotlib 的 `Poly3DCollection` 无法对多个独立实体做深度排序，四零件装配即使几何正确，图也会画错。螺栓与螺母单独渲染是正确的——正是这一点把渲染器的局限与真实缺陷区分开。装配的视觉复核需要剖视或爆炸图。

## 8. `CLAUDE.md` 的两处错误陈述已更正

- "没有 Makefile 也没有 CI"——同一个 PR 里就加了 CI。
- "重型 ML 依赖面向 24GB GPU 训练机，不面向本机"——实测：M4 Pro，24 GB 统一内存，`mps.is_available()` 为 True，bitsandbytes 有 macOS-arm64 wheel 并为 MPS 注册了 `quantize_4bit`，0.5B 上 QLoRA 约 96 ms/step。真正缺 MPS 内核的只有 bnb 的 8-bit 优化器。

未经核实的假设写进项目宪章，比写在别处更危险——它会被后续所有会话当作既定事实。

## 当前状态与下一步

```text
DSL → parser → AST → registry → compiler → FreeCAD 实体
                                    ↓
                        kernel → rules → (visual) → (type_check)
                                    ↓
                            repair ×3 → 人工移交
```

已勾选：M2 W1 与 M2 里程碑、M3 W1、M6 W1/W2、M7 W1 及 W2 的自修复轮次项。
**未**勾选且不打算含糊带过的：M6 W3（visual，缺 VLM）、M6 W4 的分类器项、M3 W2 的 30k 吞吐（未测量）、M7 W2 的待审队列。

下一步：`deploy/ui` 待审队列，以及 `defect_injection/` 缺陷用例与首次 G4 测量。

---

## 本版本涉及文件

- `dsl/compiler.py`、`dsl/roles.py`、`dsl/registry.py`、`dsl/parser.py`
- `verify/kernel.py`、`verify/rules.py`、`verify/visual.py`、`verify/type_check.py`、`verify/repair.py`
- `editor/model.py`、`editor/prompt.py`、`editor/infer.py`
- `data/synth/synthesize.py`、`data/synth/instructions.py`、`data/synth/examples.py`
- `assembly/mates.py`、`assembly/geometry.py`
- `research_page/index.html`、`research_page/render_figures.py`
- `CLAUDE.md`、`docs/prompt-template.md`、`docs/weekly_plan.md`、`docs/weekly_plan_en.md`
- `tests/`（20 → 455 项）
