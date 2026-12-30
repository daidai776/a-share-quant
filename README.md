# 个人 AI 增强型 A 股研究 / 模拟交易系统

> **硬边界**: 仅研究、回测、模拟盘。没有任何券商/下单接口，`config/settings.py` 中 `LIVE_TRADING_ENABLED = False`，回测引擎与台账在其为 True 时会直接报错退出。

## 快速安装

```powershell
pip install -r requirements.txt
```

如需本地导入持仓镜像，请复制 `examples/holdings_mirror.example.json` 为 `storage/holdings_mirror.json`（已被 `.gitignore` 忽略），填入自己的持仓后运行 `python -m paper.import_holdings`；或直接运行 `python -m paper.import_holdings --example` 试用虚构示例。同花顺目录可通过环境变量 `THS_ROOT` 配置。

## 每日工作流（核心命令）

```powershell
cd a_share_quant

python cli.py ui --port 8765                        # ★ 一键启动本地深色网页看板(盘中作战室+V2主板选股池+ETF轮动+K线研判+做T时钟)
python cli.py screen-v2 --scope main_only --top 20  # ★ V2 沪深主板实战选股池(剔除科创/创业/北交+板块龙头锚定+30日异动与MA250排雷)
python cli.py daily                                  # 0. 一键收盘实战简报(大盘环境+盯市止损预警+自选巡检)
python cli.py scan                                   # 1. 收盘后(15:30后)扫描全市场 → 研究候选清单(CSV + 终端)
python cli.py rotate --top-k 2                       # 1.5 跨资产防御型ETF动量轮动(含波动率目标仓位与国债避险)
python cli.py backtest 588000 --type etf --strategy volume_breakout  # 回测任意标的并生成 QuantStats HTML 可视化报告
python cli.py analyze 588000 --type etf --sector 科技成长 --bundle   # 2. 对候选走完整决策单 + 红队(含60m浪形/两融/解禁/龙虎榜)
python cli.py status                                 # 3. 查看账户: 持仓/回撤/止损与目标是否触发
python cli.py buy 588000 --type etf --shares 5000 --price 1.31 --strategy volume_breakout --thesis "..." --sector 科技成长 --target 1.45
python cli.py sell 588000 --price 1.40 --error NONE --notes "..."    # 平仓并写入复盘(T+1 强制)
python cli.py mark                                   # 记录当日净值(逐日回撤)
python cli.py review                                 # 按 策略×市场环境 统计盈亏与错误归因
```

`analyze` 的定性维度（宏观/行业/事件）系统**不会编造**。让 AI 研究员联网检索后写入 JSON，通过 `--notes notes.json` 传入：
`{"macro": "...", "industry": "...", "fundamental": "...", "events": "..."}`

## 架构

| 层 | 模块 | 作用 |
|---|---|---|
| 数据 | `data/provenance.py` | Sina 主源 + BaoStock 副源；逐根比对收盘价；ETF 涨跌幅板感知拆分/大额分红前复权(`split_qfq`)；滞后补齐；同日缓存；血缘元数据 |
| 高维事件 | `data/events_and_flows.py` | BaoStock 60 分钟K线、沪市两融情绪(`stock_margin_sse`)、45天限售解禁排雷、近15天龙虎榜游资识别 |
| 分析 | `analysis/` | 指标(MA5~MA250年线/RSI/ATR/量比)、月/周/日/60m ZigZag 摆动结构(含斐波那契/江恩50%)、5分钟专属做T时钟、10/30日严重异动与年线压制雷达、日本蜡烛图、道氏双指数市场环境 |
| 策略 | `backtest/strategies.py` | `vcp_breakout`、`volume_breakout`、`active_pullback_v2`、`classic_confluence`、`donchian_turtle`、`trend_momentum`、`pullback_uptrend`、`mean_reversion` |
| 轮动组合 | `backtest/etf_rotation.py`, `backtest/multi_strategy_10y.py` | 10 只股/债/金/红利 ETF 波动率目标动量轮动(含 MA60 绝对趋势门 + 每日 8% 硬止损)；3 策略 10 年组合回测 |
| 验证 | `backtest/validate.py` | 18 个标的汇总成交 + 参数网格 + 季度聚类自助法置信区间 + ETF 子样本 + 2023 后样本外 + 熊市压力年 → `storage/strategy_status.json` |
| 决策 | `decision/` | 上下文构建 → 10 项决策单(含入场区、分批、止损、目标、盈亏比) |
| 红队 | `review/redteam.py` | 从磁盘原始文件独立复算指标、流动性/趋势/解禁/龙虎榜/压力测试/本标的历史反证；**只能让结论更保守**；`--bundle` 导出复核包 |
| 风控 | `risk/gate.py` | 单笔风险≤账户2%(含2%跳空缓冲)、单标的/行业/总仓位上限、相关性减半、回撤8%减半/15%熔断 |
| 账户 | `paper/ledger.py` | 10 万模拟盘/实盘镜像台账、真实总净盈亏核算(浮动盈亏+历史已平仓盈亏)、T+1、真实费率+滑点、逐日净值、止损/目标监控、复盘日志 |
| 扫描 | `scanner/market_scanner.py`, `scanner/v2_screener.py` | 全市场合规/流动性过滤 + V2 沪深主板强势缩量回踩选股池(连板最高标锚定 + MA10/20缩量企稳 + 年线/严重异动排雷) |
| 盘中量能与日历 | `data/intraday.py`, `monitor/intraday.py` | 腾讯+新浪双源实时报价、A股 U 型成交曲线预计全天成交额、T+1 节前出金日与国债逆回购计息窗口自动提醒、20日实时量比与盘中弹窗预警 |
| 看板 | `dashboard/server.py`, `dashboard/index.html` | 零外网依赖深色网页终端（盘中作战室、V2主板选股池、ETF防御轮动、含MA250年线的SVG K线四周期研判+5m做T时钟+30日异动雷达、策略矩阵与回测报告），内置10s后台弹窗哨兵 |

## 使用时必须知道的限制（不要跳过）

1. **已通过 11 年严格验证的单标的策略有 2 个**（ETF 已启用 `split_qfq` 拆分前复权，未放宽任何门槛）：
   - `vcp_breakout`（VCP 缩量挤压突破）：**VALIDATED**（448 笔，胜率 44.9%，单笔期望 +2.325%，盈亏比 2.68，95%CI 下界 +0.774%，正收益年 75%，熊市年均值 -0.748%）。
   - `volume_breakout`（放量突破）：**VALIDATED**（623 笔，胜率 42.4%，单笔期望 +1.811%，盈亏比 2.48，95%CI 下界 +0.479%，正收益年 75%，熊市年均值 -1.566%）。
   - 其余策略：`active_pullback_v2`（11年高盈亏比 3.47，但纯价格回测胜率 27.2%，需配合盘中龙头竞价与分时均线确认）/ `classic_confluence` / `donchian_turtle` / `trend_momentum` / `pullback_uptrend` = UNPROVEN，`mean_reversion` = REJECTED。跨资产轮动 `etf_rotation`（波动率目标 10% + MA60 + 8% 硬止损）在 2016–2026 组合回测中实现夏普 0.75、2022 熊市 -8.09%，与突破类策略日相关约 0.51；三策略组合（25% VB + 25% VCP + 50% 轮动）夏普 0.76、最大回撤 14.01%。
2. 验证篮子里的个股是**当前龙头**（幸存者偏差）；系统因此额外要求"仅 ETF 子样本"也为正才判定有效。
3. 扫描只深度分析**流动性最高的约 160 只**（可用 `--stocks/--etfs` 调大，历史有同日缓存）。全市场过滤是完整的，深度因子计算不是。
4. **已接入**：60 分钟K线、5/15 分钟盘中做T节律分析、沪市两融情绪、45 天限售解禁日历、近 15 天龙虎榜明细、BaoStock 个股估值(PE-TTM / PB-MRQ 近5年分位)、`chinesecalendar` 法定节假日与出金/逆回购日历。**暂不可用**：Level-2 逐笔/盘口、完整财报附注、ETF 份额申赎明细。
5. 主决策模块基于**日线收盘数据 + 60m 结构**（盘中盯盘见 `monitor/intraday.py` 与桌面启动脚本）。
6. 波浪结构是客观 ZigZag 摆动结构，**不是**艾略特浪计数。
7. 红队是程序化审查 + 可导出的独立复核包；它不等同于一个真实的第二位研究员，重要决策仍应让另一个 AI/人看 `--bundle` 的原始数据自行复算。
8. 回测的成交假设：次日开盘价 + 固定滑点；未模拟盘口冲击。小样本结论（< 30 笔）一律标为"样本不足"。

## 测试

```powershell
python -m pytest -q        # 47 项：T+1/涨跌停/止损、真实总净盈亏、节假日出金/逆回购日历、5m做T时钟、30日严重异动与MA250雷达、V2主板选股池、ETF拆分前复权、风控闸门、红队否决等
```

## 共创与交流

本项目由 [@daidai776](https://github.com/daidai776) 与 **Antigravity AI** 结对共创并持续迭代，欢迎 Star、Fork 或提交 Issue / PR 一起交流进步。

## 免责声明

本项目仅用于个人量化研究、历史回测与模拟盘学习，**不构成任何投资建议**。系统默认且强制禁用实盘下单（`LIVE_TRADING_ENABLED = False`），严禁将本项目用于未经验证的实盘自动交易。市场有风险，决策需独立承担。
