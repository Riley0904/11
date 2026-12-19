# UM 永续：方向 + 进场研究回测

只读研究仓库。规则见 `PRE_REGISTER.md`，参数见 `config.yaml`。

```bash
python3 src/download.py
python3 run.py
```

主结果在 `outputs/summary.md`、`outputs/trades.csv`、`outputs/equity.csv`、`outputs/data_quality.md`。

R1（日线选边 + 1 小时回撤顺势）规则见 `PRE_REGISTER_R1.md`：

```bash
PYTHONPATH=. python3 run_r1.py
```

结果在 `outputs_r1/`。

换组合挖掘 M1–M4，止盈用口袋规则，见 `PRE_REGISTER_MINE.md`：

```bash
PYTHONPATH=. python3 run_mine.py
```

结果在 `outputs_mine/`。

大周期方向加裸 K，负结果后按预注册换组合，见 `PRE_REGISTER_NAKED.md`：

```bash
PYTHONPATH=. python3 run_naked.py
```

结果在 `outputs_naked/`。

第二轮挖掘 D1–D8 见 `PRE_REGISTER_NAKED2.md`：

```bash
PYTHONPATH=. python3 run_naked2.py
```

结果在 `outputs_naked2/`。
