# P2 数据格式规范 v1

**版本**：1
**定稿**：2026-11-30
**实现**：`mechgen/p2/schema.py`（序列化）、`mechgen/p2/io.py`（读写）

---

## 1. 文件组织

```
data/flower/
├── format_spec.md              本文件
├── train-00000.jsonl.zst       每 5 万链一个分片
├── train-00001.jsonl.zst
├── val-00000.jsonl.zst
├── test-00000.jsonl.zst
├── benchmark350.jsonl.zst      350 评测集（独立格式，见 §5）
├── stats.json                  统计报告
└── samples.csv                 抽样（人类可读）
```

**编码**：UTF-8，每行一个 JSON 对象，整体用 zstd 压缩。
**换行**：`\n`（LF），不用 CRLF。

---

## 2. 训练链记录

### 2.1 完整字段

```json
{
  "v": 1,
  "chain_id": "train:000001",
  "status": "ok",
  "n_steps": 5,
  "graph0": { ... },
  "deltas": [ { ... }, { ... } ],
  "provenance": { ... },
  "meta": { ... }
}
```

### 2.2 顶层字段

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `v` | int | ✓ | 格式版本，当前为 `1` |
| `chain_id` | str | ✓ | `{split}:{6位序号}`，全局唯一 |
| `status` | str | ✓ | `ok` / `parse_fail` / `delta_fail` / `check_fail` |
| `n_steps` | int | ✓ | `len(deltas)` |
| `graph0` | object | `status=ok` 时必填 | 链的起始状态 |
| `deltas` | array | `status=ok` 时必填 | 每步一个 Δ |
| `provenance` | object | ✓ | 溯源信息 |
| `meta` | object | ✓ | 索引用的元数据 |

### 2.3 `graph0`（Graph 序列化）

```json
{
  "atoms": {"m1": ["C", 0, 0, 3, 1, 0, 0]},
  "bonds": {"m1|m2": 1},
  "stereo_bonds": {"m1|m2": 3},
  "stereo_atoms": {"m1|m2": ["m1", "m3"]},
  "bond_dirs": {"m1|m2": 4}
}
```

**原子的数组格式**（固定 7 项）：

| 位置 | 字段 | 类型 | 说明 |
|---|---|---|---|
| 0 | `elem` | str | 元素符号 |
| 1 | `charge` | int | 形式电荷 |
| 2 | `radicals` | int | 未成对电子数 |
| 3 | `n_h` | int | 隐式 H 数 |
| 4 | `map_id` | int | 原子映射号，0 = 无 |
| 5 | `isotope` | int | 同位素质量数，0 = 未标记 |
| 6 | `chiral` | int | RDKit ChiralType，0–8 |

**键的表示**：`"i|j"` → 键级（1/2/3）。`i` 与 `j` 按字典序排列。

**约束**：
- 原子 key 不得含 `|` 字符
- 原子 key 不得为空或纯空白
- `bonds` 的 key 必须两端都在 `atoms` 里

### 2.4 `deltas[]`（Delta 序列化）

```json
{
  "atom": [["m1", 0, 0, 2]],
  "bond": [["m1", "m2", 2]],
  "add": {"m9": ["C", 0, 0, 4, 9, 0, 0]},
  "del": ["m3"],
  "chiral": [["m1", 2]],
  "iso": [["m1", 13]],
  "stereo": [["m1", "m2", 3]],
  "dir": [["m1", "m2", 4]],
  "expect": "a1b2c3d4",
  "kind": "original"
}
```

| 字段 | 对应 `Delta` | 元素格式 |
|---|---|---|
| `atom` | `atom_changes` | `[key, charge, radicals, n_h]` |
| `bond` | `bond_changes` | `[i, j, order]`，order=0 表示删键 |
| `add` | `added_atoms` | `{key: [7项原子数组]}` |
| `del` | `removed_atoms` | `[key]` |
| `chiral` | `chiral_changes` | `[key, chiral]` |
| `iso` | `isotope_changes` | `[key, isotope]` |
| `stereo` | `stereo_changes` | `[i, j, stereo]`，0 表示清除 |
| `dir` | `dir_changes` | `[i, j, dir]`，**有向**，0 表示清除 |
| `expect` | — | 目标状态 `signature()` 的前 8 字符 |
| `kind` | — | `original` / `bridge` |

**空字段可以省略**（反序列化时按空处理），以省空间。

**`expect` 的用途**：重放时用 `apply_checked` 后立刻比对，能马上发现断裂。

### 2.5 `provenance`

```json
{
  "source_file": "train.txt",
  "source_line": 1234,
  "h_added": 0,
  "normalized": ["proton_shift"]
}
```

| 字段 | 说明 |
|---|---|
| `source_file` | 原始文件名 |
| `source_line` | 该链在原始文件中的首行行号（1-based） |
| `h_added` | 补了多少显式 H（FlowER 已是全显式，预期 0） |
| `normalized` | 应用了哪些归一化规则（空数组表示未归一化） |

### 2.6 `meta`

```json
{
  "split": "train",
  "heavy_atoms": 44,
  "fingerprint": "a1b2c3d4e5f6"
}
```

| 字段 | 说明 |
|---|---|
| `split` | `train` / `val` / `test` |
| `heavy_atoms` | 重原子数（不含 H） |
| `fingerprint` | 反应指纹的哈希前 12 字符，用于切分与去重 |

---

## 3. 重放语义

给一条记录，重建所有中间状态：

```python
g = dict_to_graph(rec["graph0"])
states = [g]
for d in rec["deltas"]:
    delta = dict_to_delta(d)
    nxt, problems = apply_checked(g, delta)
    assert nxt is not None, problems
    assert nxt.signature()[:8] == d["expect"]   # 校验
    states.append(nxt)
    g = nxt
```

**不变量**：`len(states) == n_steps + 1`

---

## 4. 切分规则

**按反应指纹哈希分折**，而非按链随机。

```
fingerprint = sha256(首步反应物 canonical SMILES + ">>" + 末步产物 canonical SMILES)[:12]
bucket = int(fingerprint, 16) % 10
split = train if bucket < 8 else (val if bucket == 8 else test)
```

这样同一反应的所有机理变体必落同折，**泄漏率 0%**。

---

## 5. 350 benchmark 记录（独立格式）

```json
{
  "v": 1,
  "case_id": "bench350:001",
  "reactants": "CC(C)([O-])C.[N+]1(...)...",
  "final_product": "[N+]1(...)=[C-]N(...)...",
  "prod_formula": "C23H32N2",
  "min_steps": 1,
  "temp": null,
  "citation": "p 1009 Clayden, 2nd; JACS 1991, 113, 361",
  "intermediates": ["[N+]1(...)=[C-]N(...)...", null, null, null, null, null, null]
}
```

| 字段 | 来源列 |
|---|---|
| `reactants` | `Reactants` |
| `final_product` | `Final Product` |
| `prod_formula` | `Prod Formula` |
| `min_steps` | `Min Steps` |
| `temp` | `Temp (≠ RT)`，`n/a` → `null` |
| `citation` | `Clayden, 2nd Ed Textbook Citation` |
| `intermediates` | `Step 1 Target` ~ `Step 7 Target`，空串 → `null` |

**这是评测用例，不是训练数据。** 不转 Graph、不造 Δ（无原子映射，MCS 对齐重建率仅 7.73%）。

---

## 6. 校验规则

`validate_record(rec)` 必须检查：

| 检查 | 失败含义 |
|---|---|
| `v` 是已知版本 | 格式不兼容 |
| `status` 在枚举内 | 非法状态 |
| `n_steps == len(deltas)` | 计数不一致 |
| `status == ok` 时 `graph0` 与 `deltas` 存在 | 数据缺失 |
| 原子 key 非空、不含 `\|` | key 非法 |
| `bonds` 的 key 两端都在 `atoms` 里 | 悬空键 |
| 原子数组恰好 7 项 | 版本错位 |
| `deltas[].expect` 是 8 字符十六进制 | 校验位格式错 |

---

## 7. 版本演进

- 只做加法（新增可选字段），不删不改已有字段
- 修改语义时版本号 +1
- 读取端遇到不认识的版本要**明确报错**，不能静默跳过

---

## 8. 文件完整性与索引

### 8.1 分片尾部标记（trailer）

每个分片的**最后一行**必须是：

```json
{"_trailer":{"records":12345}}
```

读取时若不满足以下条件，必须报错（不可静默返回）：

- 文件末尾存在 trailer
- `records` 等于实际读到的记录数

**为什么必须**：zstd 流被截断时，解压器会**静默返回部分数据而不报错**。
没有 trailer 就无法区分"文件本来就少"和"文件被截断"。

`read_shard(path, strict=False)` 可跳过检查，仅用于故障排查抢救数据。

### 8.1.1 定期落盘（重要）

zstd 的 `stream_writer` 在 `close()` 之前**几乎不写盘**。
实测：写 5 万条（原始 150 MB）只落盘 0.01 MB。
**进程崩溃就丢全部进度。**

因此写入端必须每 `flush_every` 条调用一次 `zw.flush(zstd.FLUSH_FRAME)`，
默认 `flush_every = 2000`（约 1 MB 压缩后数据）。

**副作用**：一个分片文件里有多个 zstd frame。
读取端**必须**用 `dctx.stream_reader(f, read_across_frames=True)`，
否则只能读到第一个 frame 的数据。

### 8.1.2 定期落盘对 trailer 的影响

`flush(FLUSH_FRAME)` 与 trailer 是兼容的：
trailer 在 close 时作为最后一个 frame 写入。
若进程在 flush 之后、close 之前崩溃，文件里有数据但无 trailer
→ 读取端判为损坏（正确行为）。

### 8.2 索引文件

每个 split 一个：`{split}.index.json`

```json
{
  "split": "train",
  "total_records": 120000,
  "shards": [
    {"file": "train-00000.jsonl.zst", "bytes": 1234567, "records": 50000}
  ],
  "duplicate_chain_ids": 0,
  "duplicate_examples": []
}
```

用途：
- 快速检查各分片是否完整
- 报告重复 chain_id（写入时无法全局去重，只能在收尾扫描时报告）

`read_split` 默认会读索引并逐分片校验记录数。

### 8.3 缓存一致性

训练缓存的 `manifest.json` 记录主数据指纹（分片名 + 字节数 + mtime 的 sha256）。
主数据一旦变动，缓存即被判为过期，**拒绝使用**。
