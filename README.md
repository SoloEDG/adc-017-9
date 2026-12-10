# 变长符号序列对齐训练台

基线以帧特征和非逐帧目标符号训练小型线性模型，在本机 C++ 内核里对所有合法单调对齐作概率边际化。路径、模型梯度、逐帧符号后验及报告都来自同一条 CPU 计算链。样本是合成离散事件数据。

## 运行

需要 Python 3.9+、C++20 编译器和 Make。

```sh
make check
make bench
python3 -m alignlab fixture > tiny.ndjson
python3 -m alignlab inspect tiny.ndjson --chunk 1
python3 -m alignlab score tiny.ndjson
python3 -m alignlab report tiny.ndjson
python3 -m alignlab train tiny.ndjson --workers 3 --epochs 2 --save model.json
python3 -m alignlab train tiny.ndjson --model model.json --workers 1
make sanitize PYTHON=python3.11
```

命令默认从标准输入接收数据，其中每个 UTF-8 JSON 记录是一条样本。字段 `id` 是唯一字串，`frames` 是有限浮点帧特征矩阵，`labels` 是正整数符号序列。可选正浮点 `weight` 默认为 1，可选字符串 `cohort` 默认为 all。空符号为 0，不可作为监督符号。内核支持空帧、空目标和相邻重复目标。无法对齐的有效样本进入诊断并排除于训练分母，不会产生梯度。模型检查点保存已完成步骤、参数和速度状态。基线跑多进程数据并行，每个子进程保持全条样本与模型副本。

## 版本化样本与局部修订

样本可带 `evidence` 字段，为每个目标符号出现给出左闭右开的连续证据帧区间（与 `labels` 等长、递增且不重叠）；每次符号出现由此获得独立身份，即其在标签序列中的序号，相同符号的多次出现各自独立处理。此后可以提交修订记录而不必另存整份样本：

```json
{"rev":"r1","sample":"sample-0000","parent":"sample-0000","ops":[{"at":50,"del":0,"frames":[[0.1,-0.2]]}],"relabel":{"0":3,"2":null}}
```

`parent` 是已发布版本（样本 id 即其基础版，修订 id 即对应版本），`ops` 依次在父版坐标上替换、删除或插入连续帧，`relabel` 把出现序号映射到新符号或 null（撤标）。未重标时，只有证据完整且仍连续的出现才继承原标注；证据被部分替换或内部插帧的出现必须重标或撤标，否则整份修订被拒绝；证据被全删的出现连同符号一起删除（恰好整段替换视为证据已断，须重标）。被拒绝或未完成的修订不会发布，也不污染父版；旧版本与各分支始终按自身帧和标注解释。`train` 默认仍在各基础样本上训练，`--select 版本` 可重复选择任意有效版本训练；被拒绝的修订会列入输出的 `rejected` 诊断。

```sh
python3 -m alignlab train tiny.ndjson --select sample-0000 --select r1
make versioncheck   # 验收：512 次单帧插入修订，4 KiB 读块，峰值 RSS ≤ 52 MiB，与显式展开一致
```

ASan/UBSan 验证使用非系统签名的 Python 3.11。此机器的系统 Python 不允许动态加载 Clang 的 ASan 库。
