import { canonicalMetric, policyHelp } from "./policyMetrics.js";

// Shared bilingual dictionary, professional metric guidance, theme manager and DOM helpers.
const words = {
  setting: ["Value", "配置值"],
  toggleSeries: ["Show or hide series", "显示或隐藏此曲线"],
  compareHint: ["Select a run to inspect. Tick others to compare.", "点击查看任务，勾选叠加对比。"],
  compareLimit: ["Compare up to six runs at a time.", "最多同时对比六次训练。"],
  lastEvent: ["Last record", "最近记录"],
  fileUpdated: ["Updated", "更新于"],
  runs: ["Training runs", "训练任务"],
  searchRuns: ["Find a run", "搜索训练任务"],
  filterCharts: ["Filter charts", "筛选曲线"],
  monitor: ["Training", "训练监控"],
  addEval: ["Add evaluation data", "导入评估数据"],
  noRuns: ["Waiting for a training run", "等待训练任务"],
  noRunsHint: [
    "New runs appear here automatically. You can also open an existing output directory.",
    "新训练会自动出现在这里，也可以打开已有的训练输出目录。",
  ],
  views: ["Run views", "运行视图"],
  metrics: ["Metrics", "指标"],
  diagnostics: ["Diagnostics", "诊断"],
  compareTab: ["Compare", "对比"],
  compareTitle: ["Experiment comparison (HParams)", "多实验超参与结果对比"],
  evaluation: ["Evaluation", "评估"],
  evaluationData: ["Evaluation data", "评估数据"],
  config: ["Configuration", "配置"],
  shortConfig: ["Config", "配置"],
  logs: ["Logs", "日志"],
  axis: ["X axis", "横轴"],
  range: ["Range", "区间"],
  chooseMetrics: ["Select metrics", "选择指标"],
  display: ["Chart settings", "图表设置"],
  smoothing: ["EMA smoothing", "EMA 平滑"],
  showRaw: ["Raw", "原始线"],
  showEvents: ["Events", "事件标线"],
  stitchResumes: ["Stitch resumes", "串联续训"],
  chartWidth: ["Min chart width", "最小图宽"],
  resetRange: ["Full history", "完整历史"],
  savedConfig: ["Run configuration", "训练配置"],
  filterConfig: ["Filter parameters", "筛选参数"],
  diffOnly: ["Differences only", "仅看差异项"],
  logStream: ["Live log", "实时日志"],
  logSource: ["Log source", "日志来源"],
  close: ["Close", "关闭"],
  follow: ["Live", "实时"],
  idleLive: ["Idle", "待机"],
  paused: ["Paused", "已暂停"],
  pauseHint: ["Pause auto-refresh", "暂停自动刷新"],
  resumeHint: ["Resume auto-refresh", "恢复自动刷新"],
  toggleTheme: ["Switch light/dark theme", "切换浅色／深色主题"],
  compare: ["Compare", "对比"],
  primary: ["Primary run", "主任务"],
  initial: ["Initial", "初始训练"],
  resume: ["Resume", "续训"],
  resumesCount: ["attempts", "次记录"],
  statusRunning: ["Running", "训练中"],
  statusCompleted: ["Done", "已完成"],
  statusIdle: ["Idle", "已停止"],
  noMatches: ["No matching runs", "没有匹配的任务"],
  step: ["Optimizer step", "优化器步数"],
  samples: ["Samples processed", "已处理样本"],
  elapsed_s: ["Elapsed time (s)", "经过时间（秒）"],
  train: ["Training", "训练"],
  validation: ["Validation", "验证"],
  loss: ["Objective loss", "目标损失"],
  trainLoss: ["Train loss (100-step mean)", "训练损失（近100步均值）"],
  valLoss: ["Validation loss", "验证损失"],
  gradAndLr: ["Grad norm & LR", "梯度范数与学习率"],
  gapOrSpeed: ["Gen. gap / Speed", "泛化差距／速度"],
  grad_norm: ["Gradient norm", "梯度范数"],
  lr: ["Learning rate", "学习率"],
  dataloading_s: ["Data loading (s)", "数据加载（秒）"],
  update_s: ["Update time (s)", "更新耗时（秒）"],
  step_s: ["Total step time (s)", "单步总耗时（秒）"],
  samples_per_s: ["Throughput (samples/s)", "吞吐量（样本/秒）"],
  gpu_mem_gb: ["Peak GPU memory (GiB)", "峰值显存（GiB）"],
  grad_clipped: ["Gradient clipped (0/1)", "梯度裁剪标志"],
  skipped_updates: ["Skipped updates", "跳过更新次数"],
  nonfinite_count: ["Non-finite count", "非有限值计数"],
  "derived/step_s": ["Step time (s)", "单步耗时（秒）"],
  "derived/data_wait_ratio": ["Data wait share", "数据等待占比"],
  "derived/samples_per_s": ["Throughput (samples/s)", "吞吐量（样本/秒）"],
  "derived/clip_fraction": ["Rolling clip rate (50 steps)", "滑动梯度裁剪率（50步）"],
  "derived/generalization_gap": ["Generalization gap (Val − Train)", "泛化差距（验证 − 训练）"],
  loss_l1: ["Action L1 loss", "动作 L1 损失"],
  loss_kl: ["KL divergence", "KL 散度"],
  loss_kl_weighted: ["Weighted KL loss", "加权 KL 损失"],
  loss_prior_reconstruction_weighted: ["Weighted prior reconstruction", "先验重建加权损失"],
  prior_mean_l1: ["Prior mean action L1", "先验均值动作 L1"],
  posterior_mean_l1: ["Posterior mean action L1", "后验均值动作 L1"],
  latent_eval_kl: ["Validation KL", "验证集 KL 散度"],
  loss_action: ["Action loss", "动作损失"],
  loss_video: ["Video loss", "视频损失"],
  stepAt: ["Step", "步数"],
  unavailable: ["No record", "暂无记录"],
  noData: ["No points in this range", "当前区间没有记录点"],
  sampled: ["Extrema", "保留极值"],
  raw: ["Raw", "原始点"],
  points: ["points", "点"],
  selectHint: [
    "Drag to zoom, double-click to reset, ←/→ to inspect.",
    "拖动放大，双击复位，左右方向键逐点查看。",
  ],
  lower: ["From", "起点"],
  upper: ["To", "终点"],
  apply: ["Apply", "应用"],
  invalidRange: [
    "Enter valid bounds with start ≤ end.",
    "请输入有效的起止值，起点不能大于终点。",
  ],
  noneYet: ["Waiting for metric records…", "等待指标写入…"],
  error: ["Could not load data", "无法读取数据"],
  recordIssues: ["Malformed records", "格式异常记录"],
  nonfinite: ["Non-finite scalar values", "非有限标量值"],
  configKey: ["Parameter", "参数"],
  rawTrain: ["Training · JSONL", "训练 · JSONL"],
  rawVal: ["Validation · JSONL", "验证 · JSONL"],
  logEmpty: ["Waiting for log records…", "等待日志记录…"],
  dataset: ["Evaluation dataset", "评估数据集"],
  datasets: ["Evaluation recordings", "评估录制"],
  selectDataset: ["Select a local dataset", "选择本地数据集"],
  folderHint: [
    "Add directories outside workspace at launch with --datasets-dir.",
    "工作区外的数据目录可在启动时用 --datasets-dir 添加。",
  ],
  add: ["Add dataset", "添加数据集"],
  noDataset: ["No datasets found in configured directories.", "指定目录中暂无数据集。"],
  offlineFile: ["Import offline / closed-loop evaluation JSON", "导入离线／闭环评估 JSON"],
  fileHint: [
    "Accepts offline evaluation reports (mae_by_action) or closed-loop rollout reports (success_rate).",
    "支持框架离线评估报告（mae_by_action）或闭环成功率报告（success_rate）。",
  ],
  reportBad: [
    "Expected a valid offline or closed-loop JSON report (up to 4 MiB).",
    "请选择有效的离线评估或闭环评估 JSON 报告（最大 4 MiB）。",
  ],
  remove: ["Remove", "移出"],
  episodes: ["Episodes", "回合"],
  frames: ["Frames", "帧数"],
  fps: ["FPS", "帧率"],
  frame: ["Frame index", "帧索引"],
  episode: ["Episode", "回合"],
  actionField: ["Action channel", "动作通道"],
  trajMode: ["Analysis", "分析视图"],
  mode_position: ["Position (Action vs State)", "位置（动作 vs 状态）"],
  mode_residual: ["Residual (Action − State)", "残差（动作 − 状态）"],
  mode_velocity: ["Velocity (dq/dt)", "速度（dq/dt）"],
  mode_acceleration: ["Acceleration (d²q/dt²)", "加速度（d²q/dt²）"],
  mode_jerk: ["Jerk (d³q/dt³)", "加加速度 Jerk（d³q/dt³）"],
  residual: ["Residual (Action − State)", "残差（动作 − 状态）"],
  trajectory: ["Trajectory", "轨迹"],
  action: ["Recorded action", "记录动作"],
  "observation.state": ["Observed state", "观测状态"],
  recordedUnit: ["Unit unspecified", "单位未声明"],
  task: ["Task", "任务"],
  manifest_match: ["Checkpoint manifest matches", "Checkpoint 清单一致"],
  manifest_different: ["Checkpoint manifest differs", "Checkpoint 清单不同"],
  manifest_unverified: ["Checkpoint association unverified", "Checkpoint 关联未核实"],
  offline: ["Offline & closed-loop evaluation", "离线与闭环评估报告"],
  closedLoop: ["Closed-loop rollout reports", "闭环执行评估报告"],
  successRate: ["Success rate", "闭环成功率"],
  failureModes: ["Failure modes", "失败类型分布"],
  finalReport: ["Run directory report", "运行目录评估报告"],
  validSteps: ["Valid action steps", "有效动作步"],
  channel: ["Action channel", "动作通道"],
  evalEmpty: ["Add a recording or evaluation report", "添加评估录制或评估报告"],
  evalHint: [
    "Inspect action trajectories, residuals, velocity/acceleration/jerk smoothness, and offline or closed-loop metrics.",
    "结合当前训练查看动作轨迹、残差分布、速度/加速度/Jerk 平滑度以及离线和闭环评估。",
  ],
  imported: ["Imported report", "导入报告"],
  records: ["Records", "记录数"],
  loading: ["Loading…", "读取中…"],
  scale: ["Scale", "倍率"],
  denominator: ["Denominator", "分母"],
  reduction: ["Reduction", "聚合"],
  maxMetrics: ["Select at least one metric.", "请至少选择一项指标。"],
  findMetric: ["Find a metric or field name", "搜索指标或字段名"],
  policyMetrics: ["Policy & Objective Losses", "策略与目标损失"],
  generalizationGroup: ["Generalization & Validation", "泛化与验证"],
  optimizer: ["Optimizer & Stability", "优化器与训练稳定性"],
  systemGroup: ["Throughput & System", "吞吐量与系统耗时"],
  trainingMetrics: ["Other Training Metrics", "其他训练指标"],
  probe: ["Module Update Probes", "模块参数更新探针"],
  paired: ["Fixed training subset", "固定训练子集"],
  estimated: ["Estimate", "估算"],
  diagTitle: ["Training diagnostics", "训练诊断工作台"],
  diagScope: ["Scope", "分析范围"],
  scope_tail: ["Recent window", "最近窗口"],
  scope_range: ["Synced chart range", "同步曲线区间"],
  trainMetric: ["Focus metric", "诊断指标"],
  componentChanges: ["Loss metrics", "损失指标"],
  lossShareTitle: ["Weighted loss contributions (latest window)", "总损失各项的加权占比（最近窗口）"],
  sharePct: ["Share", "占比"],
  weightedMean: ["Weighted mean contribution", "加权后的平均贡献值"],
  targetMax: ["Target ≤", "目标上限 ≤"],
  optional: ["Optional", "选填"],
  currentWindow: ["Current slice mean", "当前区间均值"],
  previousWindow: ["Previous slice mean", "前一区间均值"],
  stageEvolution: ["Macro stage evolution (Early / Mid / Late)", "全过程三阶段演进（前／中／后期）"],
  stage_early: ["Early (0–33%)", "前期（0–33%）"],
  stage_mid: ["Middle (33–66%)", "中期（33–66%）"],
  stage_late: ["Late (66–100%)", "后期（66–100%）"],
  currentMean: ["Current", "当前均值"],
  earlierMean: ["Previous", "前窗均值"],
  change: ["Change", "变化量"],
  observations: ["records", "条记录"],
  noEarlierWindow: ["No earlier records", "尚无更早记录"],
  noObservations: ["Waiting for training records", "等待训练记录"],
  noComponents: ["No component loss values in this slice.", "此区间暂无分项损失。"],
  noValidation: ["No validation loss recorded.", "尚无验证损失记录。"],
  lowest: ["Lowest observed", "全程最低"],
  sincePreviousVal: ["vs prev eval", "较上次验证"],
  approxGapNote: ["Gap estimated from training logs", "从训练日志估算的差距"],
  meanRose: ["Increased", "均值上升"],
  meanFell: ["Decreased", "均值下降"],
  meanUnchanged: ["Unchanged", "均值持平"],
  variation: ["Distribution & tail spread", "分布与尾部波动"],
  histCount: ["Bar height counts raw records per value bin.", "柱高表示各数值区间内的原始记录数。"],
  median: ["Median (P50)", "中位数（P50）"],
  percentile90: ["90th percentile", "第 90 百分位"],
  percentile95: ["95th percentile", "第 95 百分位"],
  optimizerTiming: ["Gradients, LR & throughput", "梯度、学习率与吞吐耗时"],
  gradP95: ["Grad norm (P95)", "梯度范数（P95）"],
  dataWait: ["Data wait share", "数据等待占比"],
  threshold: ["clip C =", "阈值 C ="],
  sampleUnit: ["samples", "个样本"],
  weights: ["Weights", "权重"],
  unnamed: ["Run", "任务"],
  source: ["Source", "来源"],
  window: ["Window", "统计窗口"],
  mean: ["Mean", "均值"],
  sd: ["Std. dev.", "标准差"],
  min: ["Min", "最小值"],
  max: ["Max", "最大值"],
  slope: ["Slope / step", "每步斜率"],
  peak: ["Peak step", "峰值步数"],
  distribution: ["Distribution", "分布"],
  metric: ["Metric", "指标"],
  recordsUnit: ["records", "条"],
  byPolicy: ["Policy defaults", "恢复策略默认"],
  expand: ["Expand chart", "放大曲线"],
  exportPng: ["PNG", "导出 PNG"],
  exportCsv: ["CSV", "导出 CSV"],
  showRuns: ["Open sidebar", "展开侧栏"],
  hideRuns: ["Close sidebar", "收起侧栏"],
  previous: ["Earlier", "前移"],
  next: ["Later", "后移"],
  zoomIn: ["Zoom in", "放大"],
  zoomOut: ["Zoom out", "缩小"],
  undo: ["Undo", "撤销"],
  yScale: ["Y scale", "纵轴尺度"],
  scale_fit: ["Auto fit", "自适应"],
  scale_robust: ["Ignore outliers (P1–P98)", "去离群点（P1–P98）"],
  scale_log: ["Log scale", "对数轴 (Log)"],
  scale_zero: ["Include zero", "包含零点"],
  rawLine: ["Raw", "单步"],
  emaLine: ["EMA", "平滑"],
  firstHit: ["First at target", "首次达标"],
  noHit: ["Target not reached", "尚未达标"],
  latestVal: ["Val evals", "验证次数"],
  clipping: ["Clipped updates", "裁剪比例"],
  estimatedClip: ["from norm", "由范数推算"],
  samplesPerS: ["Samples/s", "样本/秒"],
  weight_norm: ["Weight norm", "参数范数"],
  update_norm: ["Update norm", "更新范数"],
  relative_update: ["Update / weight", "更新／参数比"],
  gradients: ["Grad tensors", "有梯度张量"],
  module: ["Module", "模块"],
  rates: ["Optimizer groups", "优化器参数组"],
  first: ["First", "起点"],
  last: ["Latest", "最新值"],
  train_eval_loss: ["Fixed train-subset loss", "固定训练子集误差"],
  generalization_gap: ["Gap vs. fixed training subset", "验证与固定训练子集的损失差"],
  gapDirection: [
    "Quantifies overfitting: $\\Delta\\mathcal{L} > 0$ widening over steps indicates memorization of training trajectories; $\\Delta\\mathcal{L} < 0$ can occur under strong augmentation or noisy training batches.",
    "量化过拟合程度：$\\Delta\\mathcal{L} > 0$ 且随训练扩大提示记忆训练轨迹；$\\Delta\\mathcal{L} < 0$ 常源于强数据增强或训练批次噪声。",
  ],
  gapPaired: [
    "Loss difference $\\Delta\\mathcal{L} = \\mathcal{L}_{\\mathrm{val}} - \\mathcal{L}_{\\mathrm{sub}}$ evaluated by the same checkpoint on held-out validation data and a fixed training subset at the same step.",
    "同一步由同一权重在验证集与固定训练子集上按相同评估口径测得的损失差 $\\Delta\\mathcal{L} = \\mathcal{L}_{\\mathrm{val}} - \\mathcal{L}_{\\mathrm{sub}}$。",
  ],
  gapWindow: [
    "Estimated gap $\\Delta\\mathcal{L} = \\mathcal{L}_{\\mathrm{val}}(t) - \\bar{\\mathcal{L}}_{\\mathrm{train},50}(t)$ against the trailing 50-record training mean ending at validation step $t$.",
    "验证损失减去截至该验证步 $t$ 最近最多 50 条训练记录均值的估计差 $\\Delta\\mathcal{L} = \\mathcal{L}_{\\mathrm{val}}(t) - \\bar{\\mathcal{L}}_{\\mathrm{train},50}(t)$。",
  ],
  gapLatest: [
    "Estimated gap $\\Delta\\mathcal{L} = \\mathcal{L}_{\\mathrm{val}} - \\bar{\\mathcal{L}}_{\\mathrm{train},100}$ between the latest validation loss and the trailing 100-record training mean.",
    "最近一次验证损失与最近最多 100 条训练记录均值之差 $\\Delta\\mathcal{L} = \\mathcal{L}_{\\mathrm{val}} - \\bar{\\mathcal{L}}_{\\mathrm{train},100}$。",
  ],
  gapGeneric: [
    "Difference between held-out validation loss and training loss, $\\Delta\\mathcal{L} = \\mathcal{L}_{\\mathrm{val}} - \\mathcal{L}_{\\mathrm{train}}$.",
    "留出验证集损失与训练损失之差 $\\Delta\\mathcal{L} = \\mathcal{L}_{\\mathrm{val}} - \\mathcal{L}_{\\mathrm{train}}$。",
  ],
  gapLatestNote: [
    "Training window may include optimizer updates logged after the latest validation checkpoint.",
    "训练均值窗口可能包含最近一次验证之后产生的更新。",
  ],
  train_eval_samples: ["Train subset size", "训练子集样本数"],
  rawTotals: ["Latest component totals", "最近分项累计量"],
  numerator: ["Numerator", "分子"],
  count: ["Count", "计数"],
  phase: ["Phase", "阶段"],
  console: ["Training console", "训练控制台"],
  train_episodes: ["Training episodes", "训练回合"],
  val_episodes: ["Validation episodes", "验证回合"],
  importCheck: ["Import resource report", "导入资源报告"],
  baseModel: ["Base model", "基座模型"],
  modelWeights: ["Model weights", "模型权重"],
  initialWeights: ["Initialization weights", "初始化权重"],
  tokenizer: ["Tokenizer", "分词器"],
  processor: ["Processor", "预处理器"],
  revision: ["Revision", "版本"],
  path: ["Path", "路径"],
  headerHash: ["Checkpoint header SHA-256", "权重文件头 SHA-256"],
  requestedPath: ["Requested path", "配置路径"],
  resolvedFiles: ["Resolved files", "解析到的文件"],
  reportNote: ["Resource note", "资源说明"],
  allParameters: ["Total parameters", "总参数量"],
  frozenParams: ["Frozen parameters", "冻结参数"],
  python: ["Python", "Python 版本"],
  git_commit: ["Git commit", "代码提交"],
  // Compare tab
  showAllAttempts: ["Show all resume attempts", "展开全部续训尝试"],
  seedBand: ["Multi-seed Mean ± Std", "多种子均值±标准差带"],
  scatterTitle: ["Hyperparameter vs. outcome", "超参数与训练结果"],
  scatterHelp: [
    "D: Mapping from a selected hyperparameter $x$ to a scalar outcome $y$ across runs (rendered as ranked bars when $x$ is constant, or a 2D scatter when $x$ varies).\nW: Isolates hyperparameter sensitivity and identifies Pareto-optimal configurations across experiments.",
    "D: 跨实验建立所选超参数 $x$ 与标量结果 $y$ 的映射关系（$x$ 相同时以并列条形对照，存在多取值时绘制二维散点）。\nW: 快速识别超参数敏感性与趋势方向，辅助筛选帕累托最优配置。",
  ],
  scatterCount: ["Runs shown", "已绘实验"],
  scatterMissing: ["Missing axis data", "缺少所选轴数据"],
  scatterShared: ["Runs at this point", "此处的实验"],
  scatterSpread: ["spread", "相差"],
  scatterLow: ["Lowest", "最低"],
  scatterHigh: ["Highest", "最高"],
  scatterTied: ["runs tied", "次实验取值相同"],
  scatterParam: ["Parameter", "比较参数"],
  scatterOutcome: ["Outcome", "结果指标"],
  outcome_val_loss_best: ["Lowest recorded validation loss per run", "每次实验取验证损失最低的那一步"],
  outcome_train_loss_mean: ["Mean loss over the latest 100 training records", "取最近最多 100 条训练损失的均值"],
  outcome_generalization_gap: ["Positive means validation loss is higher", "正值表示验证损失更高"],
  outcome_offline_mae: ["Lower values mean smaller average action errors", "数值越低，动作平均偏差越小"],
  outcome_samples_per_s: ["Higher values mean more samples processed per second", "数值越高，每秒处理的样本越多"],
  outcome_elapsed_s: ["Seconds elapsed at the latest training record", "最新训练记录对应的累计秒数"],
  parallelTitle: ["Parallel Coordinates (HParams)", "超参数平行坐标图"],
  xParam: ["X parameter", "横轴超参"],
  yOutcome: ["Y outcome", "纵轴指标"],
  colRun: ["Run", "实验"],
  colPolicy: ["Policy", "算法"],
  colStatus: ["Status", "状态"],
  colProgress: ["Progress", "进度"],
  colBestVal: ["Best val. loss", "最佳验证损失"],
  colTrainMean: ["Mean train loss", "近期训练损失均值"],
  colGap: ["Gen Gap", "泛化差距"],
  colLr: ["LR", "学习率"],
  colBatch: ["Eff Batch", "有效Batch"],
  colWeightDecay: ["Weight decay", "权重衰减"],
  colWarmup: ["Warmup", "预热步"],
  colClip: ["Clip C", "裁剪阈值"],
  colSeed: ["Seed", "种子"],
  colSpeed: ["Samples/s", "吞吐"],
  colMae: ["Offline MAE", "离线 MAE"],
  seedBandHint: ["Select 2+ runs with comparable steps to aggregate Mean ± 1 SD across seeds.", "在左侧勾选 2 个及以上可比实验即可聚合多种子均值 ± 1 标准差带。"],
  // Events
  ev_warmup_end: ["Warmup end", "预热结束"],
  ev_resume: ["Resume", "续训起点"],
  ev_validation_best: ["Best Val", "最佳验证"],
  ev_checkpoint: ["Ckpt", "保存点"],
  ev_amp_overflow: ["AMP skip", "AMP跳步"],
  ev_nonfinite: ["NaN/Inf", "非有限值"],
  ev_offline_eval: ["Eval MAE", "离线评估"],
  jumpToStep: ["Inspect", "查看曲线"],
  // Policy loss names
  loss_diffusion: ["Diffusion loss", "扩散损失"],
  loss_flow: ["Flow matching loss", "流匹配损失"],
  loss_flow_matching: ["Flow matching loss", "流匹配损失"],
  flow_loss: ["Flow matching loss", "流匹配损失"],
  fm_loss: ["Flow matching loss", "流匹配损失"],
  ce_loss: ["Token cross-entropy", "词元交叉熵"],
  action_loss: ["Action loss", "动作损失"],
  video_loss: ["Video loss", "视频损失"],
  loss_video_weighted: ["Weighted video loss", "加权视频损失"],
  loss_action_weighted: ["Weighted action loss", "加权动作损失"],
  loss_classification: ["Classification loss", "分类损失"],
  loss_classification_weighted: ["Weighted classification loss", "加权分类损失"],
  prediction_loss: ["Latent prediction loss", "潜表示预测损失"],
  sigreg_loss: ["SIGReg regularizer", "SIGReg 正则项"],
  latent_loss: ["Video feature flow loss", "视频特征流匹配损失"],
  wm_loss: ["World model loss", "世界模型损失"],
  loss_text: ["Text token loss", "文本词元损失"],
  loss_fast: ["FAST action-token loss", "FAST 动作词元损失"],
  loss_vlm: ["Vision-language token loss", "视觉语言词元损失"],
  loss_objective: ["Action objective", "动作预测损失"],
  loss_mse: ["Time-domain flow MSE", "流速度时域均方误差"],
  loss_freq: ["Frequency-domain flow loss", "流速度频域损失"],
  actionFlow: ["Action flow matching loss", "动作流匹配损失"],
  candidateL1: ["Best candidate action L1", "最佳候选动作 L1 损失"],
  paddingMetrics: ["Action sequence padding", "动作序列填充"],
  loss_score: ["Candidate score MSE", "候选评分均方误差"],
  joints_loss: ["Action coordinate MSE", "动作维度均方误差"],
  seq_wise_loss: ["Router load-balancing loss", "路由负载均衡损失"],
  router_z_loss: ["Router Z-loss", "路由 Z 损失"],
  depth_loss: ["Current depth feature loss", "当前深度特征损失"],
  future_depth_loss: ["Future depth feature loss", "未来深度特征损失"],
  future_video_loss: ["Future video feature loss", "未来视频特征损失"],
  current_video_loss: ["Current video feature loss", "当前视频特征损失"],
  losses_after_forward: ["Mean error including padded steps", "含填充时间步的平均误差"],
  losses_after_in_ep_bound: ["Mean after masking padded steps", "填充时间步误差置零后的均值"],
  losses_after_rm_padding: ["Mean after trimming action dimensions", "截取动作维度后的平均误差"],
  active_action_dims: ["Valid action values per sample", "每个样本的有效动作值数量"],
  loss_vq_reconstruction: ["Quantizer reconstruction L1", "量化器重建 L1"],
  loss_vq_commitment: ["Quantizer commitment loss", "量化器承诺损失"],
  loss_code_classification: ["Code classification loss", "编码分类损失"],
  loss_primary_code: ["Primary code focal loss", "一级编码焦点损失"],
  loss_secondary_code: ["Secondary code focal loss", "二级编码焦点损失"],
  loss_offset: ["Offset L1 loss", "偏移动作 L1 损失"],
  equal_primary_code_rate: ["Primary code match rate", "一级编码匹配率"],
  equal_secondary_code_rate: ["Secondary code match rate", "二级编码匹配率"],
  mean_batch_distinct_codes: ["Distinct codes / microbatch", "每微批次不同编码数"],
  mean_batch_distinct_combinations: ["Distinct code pairs / microbatch", "每微批次不同编码组合数"],
  mean_batch_max_action_error: ["Mean maximum action error per microbatch", "各微批次最大动作误差的平均值"],
  vq_action_error: ["Decoded action MAE", "解码动作 MAE"],
  offset_action_error: ["Corrected action MAE", "偏移修正动作 MAE"],
  action_mse_error: ["Action MSE", "动作均方误差"],
  "policy/loss": ["Policy-reported loss", "策略返回损失"],
  l1_loss: ["Action L1 loss", "动作 L1 损失"],
  kld_loss: ["KL divergence", "KL 散度"],
  kld_loss_weighted: ["Weighted KL loss", "加权 KL 损失"],
  recorded: ["Trainer report", "训练器报告"],
  supplied: ["Imported report", "导入报告"],
  badCheck: [
    "Choose a resource or launch preflight JSON for this run (up to 4 MiB).",
    "请选择当前任务的资源或启动预检 JSON（最大 4 MiB）。",
  ],
  effective_batch_size: ["Effective batch", "有效批大小"],
  training_samples: ["Training samples", "训练样本"],
  validation_samples: ["Validation samples", "验证样本"],
  excluded_samples: ["Excluded samples", "已排除样本"],
  reportMetric: ["Error measure", "误差指标"],
  bias_by_action: ["Signed bias", "有符号偏差"],
  rmse_by_action: ["RMSE", "均方根误差"],
  mae_by_action: ["MAE", "平均绝对误差"],
  p50_by_action: ["P50 abs error", "P50 绝对误差"],
  p90_by_action: ["P90 abs error", "P90 绝对误差"],
  p95_by_action: ["P95 abs error", "P95 绝对误差"],
  horizon: ["Prediction offset", "预测偏移"],
  all: ["All", "全部"],
  noConfig: ["No saved parameters match.", "没有匹配的已保存参数。"],
  bias: ["Signed bias", "有符号偏差"],
  mae: ["MAE", "平均绝对误差"],
  rmse: ["RMSE", "均方根误差"],
  rms: ["RMS", "均方根"],
  maxAbs: ["Peak |val|", "绝对峰值"],
  p50: ["P50", "P50"],
  p90: ["P90", "P90"],
  p95: ["P95", "P95"],
};

// Structured academic metric explanations: "D: <definition>\nW: <purpose>[\nN: <scope/note>]"
const help = {
  step: [
    "D: Cumulative count $t$ of completed optimizer parameter updates (continues from checkpoint step on resume).\nW: Canonical optimization-progress axis for aligning learning-rate schedules, warmup, and checkpoint selection.",
    "D: 已完成的优化器参数更新步数 $t$（续训从检查点步数延续计数）。\nW: 衡量优化进度的核心横轴，用于对齐学习率调度、预热阶段与检查点选取。",
  ],
  samples: [
    "D: Cumulative training samples processed across all ranks, $N_t = t \\cdot B_{\\mathrm{eff}}$ (including distributed batch padding).\nW: Normalizes learning curves across runs with different effective batch sizes to compare sample efficiency.",
    "D: 全部训练进程累计处理的样本总量 $N_t = t \\cdot B_{\\mathrm{eff}}$（含分布式补齐样本）。\nW: 消除不同有效批大小对横轴尺度的影响，用于跨实验公平比较样本效率。",
  ],
  elapsed_s: [
    "D: Wall-clock duration (seconds) elapsed since training loop start, including validation and checkpoint I/O.\nW: Measures end-to-end time-to-convergence and exposes non-compute overhead such as frequent evaluation or checkpoint stalls.",
    "D: 训练循环启动以来经过的挂钟时间（秒），包含验证评估与检查点写入耗时。\nW: 衡量端到端收敛时间成本，并反映验证频率或磁盘写入造成的非计算开销。",
  ],
  loss: [
    "D: Scalar empirical objective $\\mathcal{L}(\\theta)$ minimized by the optimizer; exact terms depend on the active policy.\nW: Primary indicator of optimization progress; pair with validation loss and component losses to diagnose overfitting or term dominance.",
    "D: 优化器最小化的标量训练目标 $\\mathcal{L}(\\theta)$，其具体分项取决于当前策略。\nW: 监控优化收敛的主指标；需与验证损失及分项损失联动，排查过拟合或单分项主导。",
  ],
  trainLoss: [
    "D: Trailing mean of up to 100 latest training-loss records $\\bar{\\mathcal{L}}_{\\mathrm{train},100}$ (with the latest step shown below).\nW: Suppresses mini-batch stochastic variance so genuine optimization trends remain separable from single-step noise.",
    "D: 最近最多 100 条训练损失的滑动均值 $\\bar{\\mathcal{L}}_{\\mathrm{train},100}$（下方副值为最新单步值）。\nW: 滤除小批次随机采样波动，便于稳定判读当前真实下降趋势。",
  ],
  valLoss: [
    "D: Objective evaluated on held-out demonstration episodes not seen during gradient updates, $\\mathcal{L}_{\\mathrm{val}}(\\theta_t)$.\nW: Estimates out-of-sample generalization; sustained rise while training loss falls signals overfitting and guides early stopping.",
    "D: 模型在未参与梯度更新的留出示范集上的评估损失 $\\mathcal{L}_{\\mathrm{val}}(\\theta_t)$。\nW: 衡量样本外泛化能力；若其持续回升而训练损失继续下降，则提示过拟合并指导早停与选模。",
  ],
  grad_norm: [
    "D: Global $L_2$ norm $\\|g\\|_2 = \\sqrt{\\sum_i \\|\\nabla_{\\theta_i} \\mathcal{L}\\|_2^2}$ computed after AMP unscaling and prior to gradient clipping.\nW: Tracks optimization stability: persistent spikes warn of learning-rate instability or bad batches, while collapse toward $0$ suggests vanishing gradients.",
    "D: 经混合精度反缩放后、梯度裁剪前的全局梯度 $L_2$ 范数 $\\|g\\|_2 = \\sqrt{\\sum_i \\|\\nabla_{\\theta_i} \\mathcal{L}\\|_2^2}$。\nW: 监控数值与优化稳定性：频繁尖峰提示学习率偏高或异常样本，趋近 $0$ 则提示梯度消失或饱和。",
  ],
  lr: [
    "D: Effective learning rate $\\eta_t$ applied to the primary optimizer parameter group at step $t$.\nW: Verifies warmup and decay schedule execution and anchors diagnosis of gradient-norm or loss-plateau transitions.",
    "D: 第 $t$ 步作用于主优化器参数组的实际学习率 $\\eta_t$。\nW: 核验预热与衰减调度是否按预期执行，并辅助解释梯度波动或损失平台期的转折原因。",
  ],
  grad_clipped: [
    "D: Binary step indicator $\\mathbb{I}(\\|g\\|_2 > C) \\in \\{0, 1\\}$ denoting whether pre-clip gradient norm exceeded threshold $C$.\nW: Pinpoints exact steps where gradient rescaling intervened to bound parameter jump size.",
    "D: 单步梯度裁剪指示量 $\\mathbb{I}(\\|g\\|_2 > C) \\in \\{0, 1\\}$，表示裁剪前范数是否超出阈值 $C$。\nW: 精确定位触发梯度截断的步数，辅助回溯异常批次或激进更新。",
  ],
  skipped_updates: [
    "D: Cumulative count of optimizer steps skipped due to mixed-precision (AMP) gradient overflow ($\\mathrm{Inf}/\\mathrm{NaN}$).\nW: Frequent skips waste compute, shrink the effective step budget, and indicate numerical instability under current precision or LR.",
    "D: 因混合精度（AMP）梯度溢出（$\\mathrm{Inf}/\\mathrm{NaN}$）而跳过的累计参数更新次数。\nW: 频繁跳步会损耗算力并阻滞有效学习，提示需检查数值缩放、学习率或切换 $\\mathrm{bfloat16}$。",
  ],
  nonfinite_count: [
    "D: Count of $\\mathrm{NaN}$ or $\\pm\\infty$ scalar entries recorded at step $t$.\nW: Immediate hard-failure indicator of numerical divergence; any nonzero value warrants inspecting preceding gradient norms and inputs.",
    "D: 第 $t$ 步日志中检测到的 $\\mathrm{NaN}$ 或 $\\pm\\infty$ 标量计数。\nW: 数值发散的硬告警信号；一旦大于 $0$ 应立即回溯此前步数的梯度范数与输入数据。",
  ],
  "derived/clip_fraction": [
    "D: Rolling 50-record fraction of updates exceeding the clipping threshold, $\\frac{1}{50}\\sum \\mathbb{I}(\\|g\\|_2 > C)$.\nW: Distinguishes isolated batch outliers from chronic gradient saturation where $\\|g\\|_2$ persistently hits $C$ (indicating excessive LR or overly tight $C$).",
    "D: 最近 50 条记录中触发梯度裁剪的比例 $\\frac{1}{50}\\sum \\mathbb{I}(\\|g\\|_2 > C)$。\nW: 区分偶发异常样本与持续性梯度饱和；长期高位说明学习率偏高或阈值 $C$ 过严。",
  ],
  "derived/samples_per_s": [
    "D: End-to-end training throughput $\\frac{B_{\\mathrm{eff}}}{t_{\\mathrm{step}}}$ (samples per second), where $t_{\\mathrm{step}} = t_{\\mathrm{data}} + t_{\\mathrm{update}}$.\nW: Quantifies hardware utilization and detects throughput regressions from I/O stalls, thermal throttling, or synchronization overhead.",
    "D: 端到端训练吞吐量 $\\frac{B_{\\mathrm{eff}}}{t_{\\mathrm{step}}}$（样本/秒），其中 $t_{\\mathrm{step}} = t_{\\mathrm{data}} + t_{\\mathrm{update}}$。\nW: 评估算力利用效率，及时发现由数据管道阻塞、通信同步或降频导致的吞吐下滑。",
  ],
  "derived/step_s": [
    "D: Total wall-clock duration $t_{\\mathrm{step}} = t_{\\mathrm{data}} + t_{\\mathrm{update}}$ per optimizer update (seconds).\nW: Tracks step latency stability; pair with data-wait share to decompose latency into I/O vs. GPU compute.",
    "D: 单次优化器更新的总耗时 $t_{\\mathrm{step}} = t_{\\mathrm{data}} + t_{\\mathrm{update}}$（秒）。\nW: 监测单步延迟稳定性；结合数据等待占比可进一步拆分 I/O 与 GPU 计算瓶颈。",
  ],
  "derived/data_wait_ratio": [
    "D: Fraction of step wall time spent waiting on batch loading, $\\frac{t_{\\mathrm{data}}}{t_{\\mathrm{step}}} \\in [0, 1]$.\nW: Diagnoses I/O-bound vs. compute-bound regimes: values above $0.2$ indicate DataLoader workers, decoding, or storage are starving the GPU.",
    "D: 单步总耗时中等待数据加载的占比 $\\frac{t_{\\mathrm{data}}}{t_{\\mathrm{step}}} \\in [0, 1]$。\nW: 判定系统属于数据瓶颈还是计算瓶颈；高于 $0.2$ 通常表明数据解码、进程数或磁盘 I/O 拖慢 GPU。",
  ],
  dataWait: [
    "D: Slice-averaged fraction of step wall time spent waiting on DataLoader I/O, $\\frac{t_{\\mathrm{data}}}{t_{\\mathrm{step}}}$.\nW: Diagnoses whether GPU utilization is throttled by batch fetching, video decoding, or disk bandwidth.",
    "D: 统计区间内单步耗时中 DataLoader 等待时间所占比例 $\\frac{t_{\\mathrm{data}}}{t_{\\mathrm{step}}}$。\nW: 诊断 GPU 算力是否被批次加载、视频解码或存储带宽阻塞。",
  ],
  dataloading_s: [
    "D: Wall-clock time $t_{\\mathrm{data}}$ (seconds) spent fetching microbatches on the logging rank.\nW: Pair with update time $t_{\\mathrm{update}}$ to isolate DataLoader / decoding bottlenecks from GPU compute.",
    "D: 日志进程获取微批次数据的等待耗时 $t_{\\mathrm{data}}$（秒）。\nW: 与更新耗时 $t_{\\mathrm{update}}$ 对照，区分数据读取瓶颈与 GPU 计算耗时。",
  ],
  update_s: [
    "D: Compute duration $t_{\\mathrm{update}}$ (seconds) for forward pass, backward pass, and optimizer update after batches arrive (including AMP retries).\nW: Establishes pure GPU compute cost per step and exposes kernel stalls or distributed all-reduce slowdowns.",
    "D: 批次就绪后的前向、反向传播与参数更新耗时 $t_{\\mathrm{update}}$（秒，含 AMP 溢出重试）。\nW: 反映纯 GPU 计算与通信开销，用于排查算子停顿或分布式同步变慢。",
  ],
  gpu_mem_gb: [
    "D: Peak CUDA tensor memory allocated on the logging rank during step $t$ (GiB).\nW: Tracks memory headroom for batch-size scaling and detects gradual memory leaks across steps or validation cycles.",
    "D: 第 $t$ 步日志进程所在 GPU 的峰值张量显存分配量（GiB）。\nW: 评估批大小扩容余量，并监控随训练步数或验证周期出现的渐进式显存泄漏。",
  ],
  relative_update: [
    "D: Dimensionless module update-to-weight ratio $\\frac{\\|\\Delta\\theta\\|_2}{\\|\\theta\\|_2}$ between consecutive sampled steps.\nW: Diagnoses per-module learning dynamics: values $\\ll 10^{-5}$ indicate frozen or starved sub-networks, whereas values approaching $10^{-1}$ signal overly aggressive updates.",
    "D: 模块单步参数更新量与更新前参数尺度的无量纲比值 $\\frac{\\|\\Delta\\theta\\|_2}{\\|\\theta\\|_2}$。\nW: 诊断各子模块优化活性：远低于 $10^{-5}$ 提示更新停滞或梯度断连，接近 $10^{-1}$ 则提示步长过于激进。",
  ],
  update_norm: [
    "D: Euclidean norm $\\|\\Delta\\theta\\|_2 = \\|\\theta_{t+1} - \\theta_t\\|_2$ of a module's trainable parameter change.\nW: Quantifies absolute step displacement; pair with weight norm $\\|\\theta\\|_2$ to interpret update scale consistently across layers.",
    "D: 模块可训练参数单步变化量的 $L_2$ 范数 $\\|\\Delta\\theta\\|_2 = \\|\\theta_{t+1} - \\theta_t\\|_2$。\nW: 衡量绝对参数位移幅度；需结合参数范数 $\\|\\theta\\|_2$ 判断跨层更新尺度是否均衡。",
  ],
  weight_norm: [
    "D: Pre-update $L_2$ norm $\\|\\theta_t\\|_2$ of sampled trainable parameters in the module.\nW: Tracks weight-decay regularization and guards against unbounded parameter growth or near-zero denominators distorting relative update ratios.",
    "D: 更新前模块抽样可训练参数的 $L_2$ 范数 $\\|\\theta_t\\|_2$。\nW: 监控权重衰减约束是否生效，排查参数漂移发散或分母趋零导致的更新比失真。",
  ],
  clipping: [
    "D: Empirical clipping rate $\\frac{n_{\\mathrm{clip}}}{n}$ within the analyzed slice where pre-clip $\\|g\\|_2 > C$.\nW: Summarizes gradient saturation across the selected interval to decide whether to lower LR or retune $C$.",
    "D: 当前分析区间内裁剪前梯度范数超过阈值 $C$ 的更新占比 $\\frac{n_{\\mathrm{clip}}}{n}$。\nW: 概括该区间梯度饱和程度，辅助决定是否下调学习率或调整裁剪阈值 $C$。",
  ],
  gradP95: [
    "D: 95th percentile $P_{95}(\\|g\\|_2)$ of pre-clip gradient norms in the selected slice.\nW: Captures severe upper-tail gradient spikes masked by the mean, directly informing choice of clipping threshold $C$.",
    "D: 当前区间裁剪前梯度范数的第 95 百分位 $P_{95}(\\|g\\|_2)$。\nW: 捕捉被均值掩盖的尾部梯度尖峰，为设定合理的裁剪阈值 $C$ 提供直接依据。",
  ],
  variation: [
    "D: Empirical value histogram and order-statistic spread ($P_{50}, P_{90}, P_{95}, \\sigma$, peak step, linear slope) over the active slice.\nW: Separates central tendency from heavy-tail batch spikes and non-stationary drift hidden by scalar averages.",
    "D: 当前区间内原始记录的经验分布直方图与分位离散统计（$P_{50}, P_{90}, P_{95}, \\sigma$、峰值步与斜率）。\nW: 将中心趋势与重尾尖峰、局部漂移解耦，避免仅看均值掩盖训练震荡。",
  ],
  optimizerTiming: [
    "D: Consolidated optimizer stability (clipping rate, $P_{95}(\\|g\\|_2)$, AMP skips, group LRs) and system throughput profile.\nW: Jointly rules out numerical instability, learning-rate misconfiguration, and I/O bottlenecks when diagnosing slow convergence.",
    "D: 汇总优化稳定性（裁剪率、$P_{95}(\\|g\\|_2)$、AMP 跳步、各组学习率）与系统吞吐耗时画像。\nW: 在定位收敛缓慢时，同步排查梯度失稳、学习率异常与数据 I/O 瓶颈。",
  ],
  median: [
    "D: 50th percentile ($P_{50}$) of raw records in the slice.\nW: Robust estimator of central tendency unaffected by isolated heavy-tail batch spikes.",
    "D: 当前区间原始记录的第 50 百分位（中位数 $P_{50}$）。\nW: 稳健刻画中心水平，不受偶发极端批次尖峰干扰。",
  ],
  percentile90: [
    "D: 90th percentile ($P_{90}$) of raw records — the threshold exceeded by only 10% of steps in the slice.\nW: Tracks upper-decile dispersion to monitor whether harder batches are converging alongside the median.",
    "D: 当前区间原始记录的第 90 百分位（$P_{90}$），仅 10% 的记录高于该值。\nW: 监测上十分位波动，判断困难批次是否与中位数同步收敛。",
  ],
  percentile95: [
    "D: 95th percentile ($P_{95}$) of raw records in the slice.\nW: Exposes heavy-tail spikes and worst-case batch variance obscured by mean or median curves.",
    "D: 当前区间原始记录的第 95 百分位（$P_{95}$）。\nW: 暴露被均值与中位数掩盖的重尾尖峰及困难样本误差。",
  ],
  sd: [
    "D: Sample standard deviation $\\sigma = \\sqrt{(n - 1)^{-1}\\sum_i (x_i - \\bar{x})^2}$ of raw values in the slice.\nW: Quantifies step-to-step stochastic volatility; widening $\\sigma$ at flat mean often precedes divergence or batch-mixing issues.",
    "D: 当前区间原始记录的样本标准差 $\\sigma = \\sqrt{(n - 1)^{-1}\\sum_i (x_i - \\bar{x})^2}$。\nW: 量化步间随机波动幅度；均值持平而 $\\sigma$ 扩大往往预示振荡或批次异质性增大。",
  ],
  slope: [
    "D: Ordinary least-squares linear trend $\\frac{\\mathrm{d}y}{\\mathrm{d}t}$ fitted to raw records across the slice (change per step).\nW: Quantifies instantaneous descent rate: values approaching $0$ diagnose convergence plateauing; positive values warn of regression.",
    "D: 对区间原始记录作最小二乘线性拟合得到的每步变化率 $\\frac{\\mathrm{d}y}{\\mathrm{d}t}$。\nW: 量化当前下降速率：趋近 $0$ 提示进入平台期，转正则提示指标回升或退化。",
  ],
  peak: [
    "D: Optimizer step $t^* = \\arg\\max_t y_t$ attaining the maximum raw value within the slice.\nW: Pinpoints the worst spike for one-click jump inspection of concurrent gradient norms, LR, and logs.",
    "D: 当前区间内原始值达到最大时的优化步数 $t^* = \\arg\\max_t y_t$。\nW: 快速定位最严重尖峰发生时刻，便于一键跳转核查同一步的梯度与日志。",
  ],
  previousWindow: [
    "D: Arithmetic mean of the focus metric over the immediately preceding equal-length window.\nW: Serves as the local baseline for quantifying recent improvement or degradation against the current slice.",
    "D: 紧邻当前统计窗口之前、等长历史区间内的指标算术均值。\nW: 作为局部对照基线，用于量化近期窗口相较前段的改善或回弹幅度。",
  ],
  currentWindow: [
    "D: Arithmetic mean of the focus metric across all valid records in the active slice.\nW: Summarizes current performance level for direct comparison with the preceding window.",
    "D: 当前所选统计区间内全部有效记录的算术均值。\nW: 概括当前阶段的整体表现，与前窗均值对照判断趋势方向。",
  ],
  lowest: [
    "D: Global minimum validation loss $\\min_t \\mathcal{L}_{\\mathrm{val}}(t)$ recorded across the run.\nW: Identifies the best-generalizing checkpoint and anchors overfitting drift calculations against the latest evaluation.",
    "D: 全程记录到的最低验证损失 $\\min_t \\mathcal{L}_{\\mathrm{val}}(t)$。\nW: 标定最优泛化检查点，并作为衡量后续过拟合回弹幅度的基准。",
  ],
  train_eval_loss: [
    "D: Objective evaluated on a fixed training subset using the identical eval forward pass at validation step $t$, $\\mathcal{L}_{\\mathrm{sub}}(\\theta_t)$.\nW: Eliminates batch-sampling and dropout/eval-mode mismatch so $\\mathcal{L}_{\\mathrm{val}} - \\mathcal{L}_{\\mathrm{sub}}$ measures true generalization gap.",
    "D: 验证步 $t$ 用同一权重与相同评估模式在固定训练子集上测得的损失 $\\mathcal{L}_{\\mathrm{sub}}(\\theta_t)$。\nW: 消除训练批次采样噪声与模式差异，使 $\\mathcal{L}_{\\mathrm{val}} - \\mathcal{L}_{\\mathrm{sub}}$ 精确反映真实泛化差距。",
  ],
  train_eval_samples: [
    "D: Number of demonstration samples in the fixed training subset evaluated alongside validation.\nW: Indicates statistical precision of $\\mathcal{L}_{\\mathrm{sub}}$; very small subsets yield noisier paired gap estimates.",
    "D: 与验证同步评估的固定训练子集样本数。\nW: 反映 $\\mathcal{L}_{\\mathrm{sub}}$ 的估计方差；样本过少会降低配对泛化差距的信噪比。",
  ],
  smoothing: [
    "D: Exponential moving average $s_t = \\alpha\\,s_{t-1} + (1 - \\alpha)\\,y_t$ with smoothing factor $\\alpha \\in [0, 0.99]$ ($\\alpha = 0$ shows raw points).\nW: Separates low-frequency convergence trend from high-frequency stochastic batch noise without altering logged data.",
    "D: 指数移动平均 $s_t = \\alpha\\,s_{t-1} + (1 - \\alpha)\\,y_t$（平滑系数 $\\alpha \\in [0, 0.99]$，$\\alpha = 0$ 显示原始点）。\nW: 在不改动原始数据的前提下滤除高频批次噪声，凸显低频收敛趋势。",
  ],
  yScale: [
    "D: Vertical-axis mapping mode: full range (Auto), robust $P_1\\text{–}P_{98}$ clipping (Ignore outliers), $\\log_{10}$ transform, or zero-anchored baseline.\nW: Prevents early-step spikes from compressing late-stage convergence and allows comparing decay across orders of magnitude.",
    "D: 纵轴映射方式：自适应全范围、去离群点（$P_1\\text{–}P_{98}$）、对数轴（$\\log_{10}$）或强制包含零点。\nW: 避免初期极大尖峰压扁后期收敛细节，并支持跨数量级观察损失衰减率。",
  ],
  seedBand: [
    "D: Point-wise cross-run mean $\\mu(t) \\pm \\sigma(t)$ computed across selected comparable runs at aligned optimizer steps.\nW: Separates systematic algorithmic gains from random-seed variance (standard multi-seed empirical reporting).",
    "D: 对所选可比实验在对齐步数上逐点聚合的跨种子均值与一倍标准差带 $\\mu(t) \\pm \\sigma(t)$。\nW: 将算法或超参带来的真实收益与随机种子方差解耦，符合多随机种子实验统计规范。",
  ],
  colBestVal: [
    "D: Minimum held-out validation loss $\\min_t \\mathcal{L}_{\\mathrm{val}}(t)$ achieved by each run and the step at which it occurred.\nW: Primary cross-run generalization ranking metric for selecting top checkpoints and configurations.",
    "D: 各实验全程取得的最低留出验证损失 $\\min_t \\mathcal{L}_{\\mathrm{val}}(t)$ 及其对应步数。\nW: 跨实验泛化性能排序与最优配置筛选的核心依据。",
  ],
  colTrainMean: [
    "D: Trailing 100-record mean training loss $\\bar{\\mathcal{L}}_{\\mathrm{train},100}$ at each run's latest state.\nW: Compares optimization fit across runs while filtering single-step batch variance.",
    "D: 各实验最新状态下最近最多 100 条训练记录的平均损失 $\\bar{\\mathcal{L}}_{\\mathrm{train},100}$。\nW: 在滤除单步采样波动后横向比较不同实验的训练拟合水平。",
  ],
  colMae: [
    "D: Unweighted arithmetic mean of per-channel offline action MAEs reported for the run.\nW: Single-number cross-run screening metric; inspect per-channel Evaluation tables to compare joints in physical units.",
    "D: 离线评估报告中各动作通道 MAE 的等权算术平均。\nW: 用于跨实验快速初筛；因各通道量纲可能不同，细粒度对比请查看评估页原单位分通道表。",
  ],
  mae_by_action: [
    "D: Per-channel mean absolute error $\\mathrm{MAE}_d = \\frac{1}{N}\\sum_i |\\hat{a}_{i,d} - a_{i,d}|$ over valid steps in channel $d$'s physical unit.\nW: Quantifies typical action deviation per joint/actuator without quadratic outlier amplification.",
    "D: 有效时间步上各动作通道的平均绝对误差 $\\mathrm{MAE}_d = \\frac{1}{N}\\sum_i |\\hat{a}_{i,d} - a_{i,d}|$（沿用原物理单位）。\nW: 直观衡量每个关节／执行器的典型跟踪偏差，不被偶发离群帧二次放大。",
  ],
  bias_by_action: [
    "D: Per-channel signed mean error $\\mathrm{Bias}_d = \\frac{1}{N}\\sum_i (\\hat{a}_{i,d} - a_{i,d})$ in physical units.\nW: Detects systematic directional offset (e.g., persistent lag, gravity sag, or calibration drift) hidden by unsigned MAE.",
    "D: 各动作通道的有符号平均误差 $\\mathrm{Bias}_d = \\frac{1}{N}\\sum_i (\\hat{a}_{i,d} - a_{i,d})$（沿用原物理单位）。\nW: 暴露被无符号 MAE 掩盖的系统性单向偏移（如持续滞后、重力下垂或标定零偏）。",
  ],
  rmse_by_action: [
    "D: Per-channel root mean squared error $\\mathrm{RMSE}_d = \\sqrt{(1/N)\\sum_i (\\hat{a}_{i,d} - a_{i,d})^2}$ in physical units.\nW: Penalizes large action errors more heavily than MAE; a high $\\mathrm{RMSE}/\\mathrm{MAE}$ ratio signals intermittent large spikes.",
    "D: 各动作通道的均方根误差 $\\mathrm{RMSE}_d = \\sqrt{(1/N)\\sum_i (\\hat{a}_{i,d} - a_{i,d})^2}$（沿用原物理单位）。\nW: 对大误差更敏感；$\\mathrm{RMSE}/\\mathrm{MAE}$ 偏高表明存在间歇性大幅动作偏差。",
  ],
  p50_by_action: [
    "D: Per-channel median absolute error $P_{50}(|\\hat{a}_d - a_d|)$ over valid steps.\nW: Measures typical tracking accuracy under normal frames, insensitive to occasional contact or transition outliers.",
    "D: 各动作通道绝对误差的中位数 $P_{50}(|\\hat{a}_d - a_d|)$。\nW: 反映常规帧下的典型跟踪精度，不受偶发接触突变或离群帧影响。",
  ],
  p90_by_action: [
    "D: Per-channel 90th-percentile absolute error $P_{90}(|\\hat{a}_d - a_d|)$ over valid steps.\nW: Quantifies upper-decile tracking error during harder task phases (e.g., grasp approach or fine alignment).",
    "D: 各动作通道绝对误差的第 90 百分位 $P_{90}(|\\hat{a}_d - a_d|)$。\nW: 量化困难任务阶段（如抓取逼近、精细对齐）的尾部误差水平。",
  ],
  p95_by_action: [
    "D: Per-channel 95th-percentile absolute error $P_{95}(|\\hat{a}_d - a_d|)$ over valid steps.\nW: Exposes near-worst-case tracking error per actuator, critical for judging deployment safety and task reliability.",
    "D: 各动作通道绝对误差的第 95 百分位 $P_{95}(|\\hat{a}_d - a_d|)$。\nW: 揭示各执行器的近最坏跟踪误差，用于评估真机部署的安全性与成功率风险。",
  ],
  bias: [
    "D: Signed temporal mean residual $\\frac{1}{T}\\sum_t (a_t - s_t)$ between commanded action and observed state across the episode.\nW: Reveals persistent directional tracking offset or steady-state actuator lag along the trajectory.",
    "D: 回合内指令动作与观测状态残差的有符号均值 $\\frac{1}{T}\\sum_t (a_t - s_t)$。\nW: 识别轨迹中持续存在的单向跟踪偏移或执行器稳态滞后。",
  ],
  mae: [
    "D: Episode mean absolute residual $\\frac{1}{T}\\sum_t |a_t - s_t|$ in the channel's recorded unit.\nW: Summarizes average tracking discrepancy between commanded action and realized robot state.",
    "D: 回合内动作—状态残差的平均绝对值 $\\frac{1}{T}\\sum_t |a_t - s_t|$（沿用通道原单位）。\nW: 概括指令动作与实际执行状态之间的平均跟踪差距。",
  ],
  rmse: [
    "D: Episode root mean squared residual $\\sqrt{(1/T)\\sum_t (a_t - s_t)^2}$.\nW: Emphasizes large transient tracking errors relative to MAE, highlighting abrupt command jumps.",
    "D: 回合内残差的均方根 $\\sqrt{(1/T)\\sum_t (a_t - s_t)^2}$。\nW: 相较 MAE 放大瞬态大偏差，用于捕捉突发性指令跳变或严重滞后。",
  ],
  rms: [
    "D: Root mean square magnitude $\\sqrt{(1/T)\\sum_t x_t^2}$ of the active kinematic derivative (velocity, acceleration, or jerk).\nW: Quantifies overall trajectory energy and smoothness; excessive RMS jerk indicates mechanical chatter or unsmooth control.",
    "D: 当前运动学导数（速度、加速度或加加速度 Jerk）的均方根幅值 $\\sqrt{(1/T)\\sum_t x_t^2}$。\nW: 量化轨迹整体能量与平滑度；Jerk 均方根过高提示高频抖振，易损伤电机与传动机构。",
  ],
  maxAbs: [
    "D: Peak absolute magnitude $\\max_t |x_t|$ attained across the episode.\nW: Checks hard physical safety ceilings (maximum residual, velocity, acceleration, or jerk spike).",
    "D: 回合内序列绝对值的全局峰值 $\\max_t |x_t|$。\nW: 核验最大残差、速度、加速度或 Jerk 尖峰是否触及物理安全与执行器极限。",
  ],
  p50: [
    "D: Median absolute magnitude $P_{50}(|x_t|)$ across frames in the episode.\nW: Captures typical steady-state magnitude without distortion from brief motion transients.",
    "D: 回合内各帧绝对值的中位数 $P_{50}(|x_t|)$。\nW: 刻画常态运行阶段的典型幅值，不受短暂运动突变影响。",
  ],
  p90: [
    "D: 90th-percentile absolute magnitude $P_{90}(|x_t|)$ across frames in the episode.\nW: Summarizes high-activity tracking error during demanding segments of the trajectory.",
    "D: 回合内各帧绝对值的第 90 百分位 $P_{90}(|x_t|)$。\nW: 概括轨迹高动态或困难区段的误差上界水平。",
  ],
  p95: [
    "D: 95th-percentile absolute magnitude $P_{95}(|x_t|)$ across frames in the episode.\nW: Quantifies near-peak tail amplitude robustly against single-frame sensor glitches.",
    "D: 回合内各帧绝对值的第 95 百分位 $P_{95}(|x_t|)$。\nW: 稳健量化近峰值尾部幅度，同时规避单帧采样毛刺带来的误判。",
  ],
  "optimizer.lr": [
    "D: Configured base/peak learning rate $\\eta_{\\max}$ prior to scheduler warmup and decay.\nW: Primary step-size hyperparameter governing convergence speed vs. optimization stability.",
    "D: 应用学习率调度前配置的基础／峰值学习率 $\\eta_{\\max}$。\nW: 控制收敛速度与优化稳定性的核心步长超参数。",
  ],
  "optimizer.grad_clip_norm": [
    "D: Global $L_2$ gradient clipping threshold $C$ ($C \\le 0$ disables clipping), drawn as a dashed reference on Gradient norm.\nW: Bounds single-step parameter displacement against exploding gradients or corrupted batches.",
    "D: 全局 $L_2$ 梯度裁剪阈值 $C$（$C \\le 0$ 表示关闭），同步以虚线绘制在梯度范数曲线上。\nW: 抑制梯度爆炸或异常批次导致的失控参数跳变。",
  ],
  "optimizer.weight_decay": [
    "D: Decoupled weight decay coefficient $\\lambda_{\\mathrm{wd}}$ penalizing parameter magnitude.\nW: Regularizes model capacity to curb overfitting and stabilize long-horizon weight norms.",
    "D: 解耦权重衰减正则化系数 $\\lambda_{\\mathrm{wd}}$。\nW: 约束参数范数增长、缓解过拟合，并维持长周期训练的数值稳定。",
  ],
  "scheduler.warmup_steps": [
    "D: Number of initial optimizer steps $T_{\\mathrm{warm}}$ ramping $\\eta_t$ from $0$ to $\\eta_{\\max}$ (marked vertically on charts).\nW: Stabilizes early adaptive-optimizer moment estimates before applying full learning rate.",
    "D: 学习率从 $0$ 爬坡至峰值 $\\eta_{\\max}$ 的初始预热步数 $T_{\\mathrm{warm}}$（在曲线上以竖向事件线标示）。\nW: 在自适应优化器一／二阶矩估计稳定前缓冲初期大梯度冲击。",
  ],
  batch_size: [
    "D: Per-device microbatch size $B$; effective batch size is $B_{\\mathrm{eff}} = B \\times A_{\\mathrm{accum}} \\times W_{\\mathrm{ranks}}$.\nW: Controls per-GPU memory footprint while $B_{\\mathrm{eff}}$ determines gradient noise scale and sample throughput.",
    "D: 单卡微批次样本数 $B$；有效批大小 $B_{\\mathrm{eff}} = B \\times A_{\\mathrm{accum}} \\times W_{\\mathrm{ranks}}$。\nW: 决定单卡显存占用，并与梯度累积和进程数共同决定梯度估计方差与吞吐。",
  ],
  effective_batch_size: [
    "D: Effective global batch size $B_{\\mathrm{eff}} = B \\times A_{\\mathrm{accum}} \\times W_{\\mathrm{ranks}}$ per optimizer update.\nW: Sets the gradient noise scale; scaling $B_{\\mathrm{eff}}$ generally requires co-tuning learning rate $\\eta_{\\max}$ and step budget.",
    "D: 单次优化器更新对应的全局有效批大小 $B_{\\mathrm{eff}} = B \\times A_{\\mathrm{accum}} \\times W_{\\mathrm{ranks}}$。\nW: 决定梯度估计的信噪比；调整 $B_{\\mathrm{eff}}$ 时通常需协同缩放学习率 $\\eta_{\\max}$ 与总步数。",
  ],
  seed: [
    "D: Pseudo-random number generator (PRNG) seed initializing parameter weights, data shuffling, and noise sampling.\nW: Controls reproducibility and enables multi-seed evaluation to separate true gains from stochastic variance.",
    "D: 初始化模型权重、数据打乱与扩散／流采样噪声的伪随机数种子。\nW: 保证实验可复现性，并支持多随机种子对照以区分真实增益与随机方差。",
  ],
  mixed_precision: [
    "D: Autocast numerical precision mode (none / bfloat16 / float16) used for forward and backward passes.\nW: Trades mantissa precision for tensor-core throughput and memory savings; bfloat16 preserves fp32 exponent range to avoid AMP overflows.",
    "D: 前反向计算采用的自动混合精度模式（none / bfloat16 / float16）。\nW: 以较低尾数位宽换取吞吐与显存收益；bfloat16 保留 fp32 动态范围，可显著减少 AMP 梯度溢出。",
  ],
  frozenParams: [
    "D: Count and share of model parameters initialized with requires_grad = False.\nW: Verifies that intended pretrained backbones remain frozen as configured and confirms the active trainable parameter budget.",
    "D: 启动时冻结（requires_grad = False）的参数总量与占比。\nW: 核验预训练主干是否按预期冻结，明确实际参与微调的可训练参数规模。",
  ],
};

export const $ = (id) => document.getElementById(id);

const requestedLang =
  new URL(location.href).searchParams.get("lang") || localStorage.getItem("am:lang") || "en";
export let lang = requestedLang.startsWith("zh") ? "zh" : "en";
export function toggleLang() {
  lang = lang === "zh" ? "en" : "zh";
  localStorage.setItem("am:lang", lang);
}

// Theme management (light / dark)
const storedTheme = localStorage.getItem("am:theme");
export let theme =
  storedTheme === "dark" || storedTheme === "light"
    ? storedTheme
    : matchMedia("(prefers-color-scheme: dark)").matches
      ? "dark"
      : "light";

const themeListeners = new Set();
export function onThemeChange(fn) {
  themeListeners.add(fn);
  return () => themeListeners.delete(fn);
}
export function applyTheme() {
  document.documentElement.dataset.theme = theme;
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.content = theme === "dark" ? "#151a23" : "#ffffff";
  const icon = $("theme-icon");
  if (icon) icon.setAttribute("href", theme === "dark" ? "#icon-sun" : "#icon-moon");
  for (const fn of themeListeners) fn(theme);
}
export function toggleTheme() {
  theme = theme === "dark" ? "light" : "dark";
  localStorage.setItem("am:theme", theme);
  applyTheme();
}

export function t(key) {
  const zh = lang === "zh";
  if (Object.hasOwn(words, key)) return words[key][zh ? 1 : 0];
  const canonical = canonicalMetric(key);
  if (canonical !== key) return t(canonical);
  let m = /^classification_confusion_dim_(\d+)_(\d+)_(\d+)$/.exec(key);
  if (m)
    return zh
      ? `维度 ${m[1]} · 实际 ${m[2]} → 预测 ${m[3]}`
      : `Dim ${m[1]} · actual ${m[2]} → predicted ${m[3]}`;
  m = /^classification_dim_(\d+)_class_(\d+)_(recall|support)$/.exec(key);
  if (m)
    return zh
      ? `维度 ${m[1]} · 类别 ${m[2]} ${m[3] === "recall" ? "召回率" : "样本数"}`
      : `Dim ${m[1]} · class ${m[2]} ${m[3]}`;
  m = /^classification_dim_(\d+)_macro_recall$/.exec(key);
  if (m) return zh ? `维度 ${m[1]} · 宏平均召回率` : `Dim ${m[1]} · macro recall`;
  m = /^loss_classification_dim_(\d+)$/.exec(key);
  if (m) return t("loss_classification") + " · " + (zh ? "维度 " : "dim ") + m[1];
  if (key.startsWith("loss_l1_")) return t("loss_l1") + " · " + key.slice(8);
  if (key.startsWith("lr/")) return t("lr") + " · " + (zh ? "参数组 " : "group ") + key.slice(3);
  if (key.startsWith("module/")) {
    const [, mod, qty] = key.split("/");
    return `${mod} · ${t(qty)}`;
  }
  return key;
}

export function metricTitle(key, runs) {
  const sources = runs.length > 1
    ? runs.filter((r) => Object.values(r.phases || {}).some((p) => p.metrics?.includes(key)))
    : runs;
  const names = new Set(sources.map((run) => {
    const metric = canonicalMetric(key, run);
    if (run.policy === "smolvla" && (metric === "loss" || run.objective_aliases?.includes(key)))
      return t("actionFlow");
    if (run.policy === "xiaomi_robotics1" && metric === "loss_l1") return t("candidateL1");
    if (["openwam", "fastwam"].includes(run.policy) && ["loss_video", "loss_action"].includes(metric))
      return t(metric + "_weighted");
    return t(metric);
  }));
  return names.size === 1 ? [...names][0] : t(key);
}

export function fmt(v, compact = false) {
  if (!Number.isFinite(v)) return "—";
  if (!compact && Number.isSafeInteger(v)) return v.toLocaleString(lang);
  const a = Math.abs(v);
  if (a && (a < 0.001 || a >= 1e7)) return v.toExponential(2);
  return v.toLocaleString(lang, { maximumSignificantDigits: compact ? 4 : 6 });
}

export function fmtPct(v, compact = true) {
  if (!Number.isFinite(v)) return "—";
  return fmt(v, compact) + "%";
}

export function fmtDuration(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "—";
  if (seconds < 60) return fmt(seconds, true) + "s";
  const m = Math.floor(seconds / 60);
  if (m < 60) return `${m}m ${Math.round(seconds % 60)}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${m % 60}m`;
}

export function gapDescription(source, validation, training) {
  const method = { paired: "gapPaired", approx_window: "gapWindow", latest_mean: "gapLatest" }[source];
  const lines = [
    "D: " + t(method || "gapGeneric"),
    "W: " + t("gapDirection"),
  ];
  const notes = [];
  if (Number.isFinite(validation) && Number.isFinite(training)) {
    const diff = validation - training;
    notes.push(
      `${t("validation")} ${fmt(validation)} − ${t("train")} ${fmt(training)} = ${diff > 0 ? "+" : ""}${fmt(diff)}`,
    );
  }
  if (source === "latest_mean") notes.push(t("gapLatestNote"));
  if (notes.length) lines.push("N: " + notes.join(" · "));
  return lines.join("\n");
}

export function explain(key, spec, run) {
  const i = lang === "zh" ? 1 : 0;
  if (key === "generalization_gap") return gapDescription("paired");
  if (key === "derived/generalization_gap") return gapDescription();
  const definition = policyHelp(key, run);
  if (definition) {
    if (Number.isFinite(spec?.scale) && spec.scale !== 1)
      return (
        definition[i] +
        (i
          ? `\nN: 记录权重 $\\lambda = ${fmt(spec.scale)}$。`
          : `\nN: Recorded weight $\\lambda = ${fmt(spec.scale)}$.`)
      );
    return definition[i];
  }
  const alias = { step_s: "derived/step_s", samples_per_s: "derived/samples_per_s" };
  let text = help[key]?.[i] || help[alias[key]]?.[i] || "";
  if (key.startsWith("module/")) {
    const quantity = key.split("/")[2];
    text = help[quantity]?.[i] || "";
  } else if (key.startsWith("lr/")) {
    const group = key.slice(3);
    text = [
      `D: Effective learning rate $\\eta_t$ applied to optimizer parameter group ${group} at step $t$.\nW: Verifies differential learning rates (e.g., backbone vs. action head) and scheduler progression.`,
      `D: 第 $t$ 步作用于优化器参数组 ${group} 的实际学习率 $\\eta_t$。\nW: 核验分组学习率（如主干网络与动作头）及调度曲线是否按配置生效。`,
    ][i];
  }
  if (!text && spec) {
    const parts = [
      spec.source !== key && spec.source,
      spec.reduction &&
        t("reduction") +
          ": " +
          (spec.reduction === "mean" ? t("mean") : spec.reduction === "sum" ? ["sum", "求和"][i] : spec.reduction),
      spec.denominator && t("denominator") + ": " + spec.denominator,
      spec.scale != null && spec.scale !== 1 && t("scale") + " ×" + spec.scale,
    ].filter(Boolean);
    return parts.length ? "N: " + parts.join(" · ") : "";
  }
  return text;
}

export function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
}
export function opt(value, text) {
  return new Option(text, value);
}
export function btn(text, action, cls = "secondary") {
  const node = el("button", cls, text);
  node.type = "button";
  node.onclick = action;
  return node;
}
// Offline, DOM-safe inline math renderer ($...$) and structured tooltip formatter
const MATH_SYMBOLS = {
  alpha: ["α", 1], beta: ["β", 1], gamma: ["γ", 1], delta: ["δ", 1],
  epsilon: ["ε", 1], varepsilon: ["ε", 1], eta: ["η", 1], theta: ["θ", 1],
  lambda: ["λ", 1], mu: ["μ", 1], nu: ["ν", 1], pi: ["π", 1], rho: ["ρ", 1],
  sigma: ["σ", 1], tau: ["τ", 1], phi: ["φ", 1], varphi: ["φ", 1], psi: ["ψ", 1], omega: ["ω", 1],
  Delta: ["Δ", 0], Sigma: ["Σ", 0], Omega: ["Ω", 0], Lambda: ["Λ", 0], Theta: ["Θ", 0], Phi: ["Φ", 0],
  nabla: ["∇", 0], partial: ["∂", 0], infty: ["∞", 0], sum: ["∑", 0], prod: ["∏", 0], ell: ["ℓ", 0],
  cdot: ["·", 2], times: ["×", 2], pm: ["±", 2], mp: ["∓", 2],
  le: ["≤", 2], leq: ["≤", 2], ge: ["≥", 2], geq: ["≥", 2], ll: ["≪", 2], gg: ["≫", 2],
  ne: ["≠", 2], neq: ["≠", 2], approx: ["≈", 2], sim: ["∼", 2], equiv: ["≡", 2], propto: ["∝", 2],
  to: ["→", 2], rightarrow: ["→", 2], leftarrow: ["←", 2], leftrightarrow: ["↔", 2], mapsto: ["↦", 2],
  mid: ["|", 2], parallel: ["‖", 2], in: ["∈", 2], notin: ["∉", 2], subset: ["⊂", 2],
  vert: ["|", 0], Vert: ["‖", 0], forall: ["∀", 0], exists: ["∃", 0],
  dots: ["…", 0], ldots: ["…", 0], cdots: ["⋯", 0],
};
const MATH_FUNCS = new Set(["log", "exp", "min", "max", "arg", "sin", "cos", "tan"]);
const MATH_BB = { E: "𝔼", R: "ℝ", N: "ℕ", Z: "ℤ", I: "𝕀", P: "ℙ" };
const MATH_CAL = { L: "ℒ", N: "𝒩", F: "ℱ", D: "𝒟", B: "ℬ", O: "𝒪", V: "𝒱", X: "𝒳" };

function readMathArg(src, start) {
  let i = start;
  while (i < src.length && src[i] === " ") i++;
  if (i >= src.length) return ["", i];
  if (src[i] === "{") {
    let depth = 1, j = i + 1;
    while (j < src.length && depth > 0) {
      if (src[j] === "\\" && j + 1 < src.length) {
        j += 2;
        continue;
      }
      if (src[j] === "{") depth++;
      else if (src[j] === "}") depth--;
      j++;
    }
    return [src.slice(i + 1, depth === 0 ? j - 1 : j), j];
  }
  if (src[i] === "\\") {
    if (i + 1 >= src.length) return ["\\", i + 1];
    if (!/[A-Za-z]/.test(src[i + 1])) return [src.slice(i, i + 2), i + 2];
    let j = i + 1;
    while (j < src.length && /[A-Za-z]/.test(src[j])) j++;
    return [src.slice(i, j), j];
  }
  return [src[i], i + 1];
}

function renderMathFrag(src) {
  const frag = document.createDocumentFragment();
  let i = 0;
  let prevKind = "start";
  const makeOp = (ch) => el("span", prevKind === "start" ? "mop mop-lead" : "mop", ch);
  const makeSym = (ch) => el("span", "msym", ch);

  while (i < src.length) {
    const ch = src[i];
    if (ch === " ") {
      i++;
      continue;
    }
    let node = null;
    let kind = "atom";

    if (ch === "\\") {
      if (i + 1 >= src.length) {
        i++;
        continue;
      }
      const next = src[i + 1];
      if (!/[A-Za-z]/.test(next)) {
        i += 2;
        if (next === "|") {
          node = makeSym("‖");
          kind = prevKind === "atom" ? "atom" : "open";
        } else if (next === ",") {
          node = document.createTextNode("\u2009");
          kind = prevKind;
        } else if (next === ";" || next === " ") {
          node = document.createTextNode("\u2005");
          kind = prevKind;
        } else {
          node = document.createTextNode(next);
          kind = next === "{" ? "open" : "atom";
        }
      } else {
        let j = i + 1;
        while (j < src.length && /[A-Za-z]/.test(src[j])) j++;
        const cmd = src.slice(i + 1, j);
        i = j;
        if (cmd === "mathrm" || cmd === "text" || cmd === "operatorname") {
          const [arg, nextI] = readMathArg(src, i);
          i = nextI;
          node = el("span", "mrm", arg.replace(/\\_/g, "_"));
        } else if (cmd === "mathbf") {
          const [arg, nextI] = readMathArg(src, i);
          i = nextI;
          node = el("span", "mbf", arg);
        } else if (cmd === "mathbb") {
          const [arg, nextI] = readMathArg(src, i);
          i = nextI;
          node = makeSym([...arg].map((c) => MATH_BB[c] || c).join(""));
        } else if (cmd === "mathcal") {
          const [arg, nextI] = readMathArg(src, i);
          i = nextI;
          node = makeSym([...arg].map((c) => MATH_CAL[c] || c).join(""));
        } else if (cmd === "hat" || cmd === "bar" || cmd === "tilde") {
          const [arg, nextI] = readMathArg(src, i);
          i = nextI;
          const wrap = el("span", "m" + cmd);
          wrap.append(renderMathFrag(arg));
          node = wrap;
        } else if (cmd === "sqrt") {
          const [arg, nextI] = readMathArg(src, i);
          i = nextI;
          const wrap = el("span", "msqrt");
          const body = el("span", "msqrt-body");
          body.append(renderMathFrag(arg));
          wrap.append(el("span", "msqrt-sign", "√"), body);
          node = wrap;
        } else if (cmd === "frac") {
          const [num, n1] = readMathArg(src, i);
          const [den, n2] = readMathArg(src, n1);
          i = n2;
          const wrap = el("span", "mfrac");
          const top = el("span", "mnum");
          top.append(renderMathFrag(num));
          const bot = el("span", "mden");
          bot.append(renderMathFrag(den));
          wrap.append(top, bot);
          node = wrap;
        } else if (MATH_FUNCS.has(cmd)) {
          node = el("span", "mrm", cmd);
        } else if (Object.hasOwn(MATH_SYMBOLS, cmd)) {
          const [sym, flag] = MATH_SYMBOLS[cmd];
          if (flag === 1) {
            node = el("var", "mgreek", sym);
          } else if (flag === 2) {
            node = (cmd === "pm" || cmd === "mp") && prevKind !== "atom" ? makeSym(sym) : makeOp(sym);
            kind = "op";
          } else {
            node = makeSym(sym);
            kind = cmd === "sum" || cmd === "prod" ? "op" : "atom";
          }
        } else {
          node = document.createTextNode(cmd);
        }
      }
    } else if (ch === "{") {
      const [arg, nextI] = readMathArg(src, i);
      i = nextI;
      const span = document.createElement("span");
      span.append(renderMathFrag(arg));
      node = span;
    } else if (ch === "_" || ch === "^") {
      const [arg, nextI] = readMathArg(src, i + 1);
      i = nextI;
      const script = document.createElement(ch === "_" ? "sub" : "sup");
      script.append(renderMathFrag(arg));
      frag.append(script);
      prevKind = "atom";
      continue;
    } else if (ch === "-" || ch === "+") {
      i++;
      const sym = ch === "-" ? "−" : "+";
      node = prevKind === "atom" ? makeOp(sym) : document.createTextNode(sym);
      kind = "op";
    } else if (ch === "=" || ch === "<" || ch === ">") {
      i++;
      node = makeOp(ch);
      kind = "op";
    } else if (ch === "," || ch === ";") {
      i++;
      node = document.createTextNode(ch + "\u2009");
      kind = "op";
    } else if (ch === "(" || ch === "[") {
      i++;
      node = document.createTextNode(ch);
      kind = "open";
    } else if (ch === ")" || ch === "]" || ch === "|") {
      i++;
      node = document.createTextNode(ch);
      kind = ch === "|" && prevKind !== "atom" ? "open" : "atom";
    } else if (/[A-Za-z]/.test(ch)) {
      i++;
      node = el("var", null, ch);
    } else {
      i++;
      node = document.createTextNode(ch);
    }

    let subArg = null, supArg = null;
    while (i < src.length) {
      let peek = i;
      while (peek < src.length && src[peek] === " ") peek++;
      if (src[peek] === "_" && subArg == null) {
        const [arg, nextI] = readMathArg(src, peek + 1);
        subArg = arg;
        i = nextI;
      } else if (src[peek] === "^" && supArg == null) {
        const [arg, nextI] = readMathArg(src, peek + 1);
        supArg = arg;
        i = nextI;
      } else {
        break;
      }
    }

    if (node) frag.append(node);
    if (subArg != null && supArg != null) {
      const pair = el("span", "msubsup");
      const sup = el("span", "msup");
      sup.append(renderMathFrag(supArg));
      const sub = el("span", "msub");
      sub.append(renderMathFrag(subArg));
      pair.append(sup, sub);
      frag.append(pair);
      kind = "atom";
    } else if (subArg != null) {
      const sub = document.createElement("sub");
      sub.append(renderMathFrag(subArg));
      frag.append(sub);
      kind = "atom";
    } else if (supArg != null) {
      const sup = document.createElement("sup");
      sup.append(renderMathFrag(supArg));
      frag.append(sup);
      kind = "atom";
    }
    prevKind = kind;
  }
  return frag;
}

function appendMathText(parent, text) {
  let last = 0;
  const re = /\$([^$\n]+)\$/g;
  let m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) parent.append(document.createTextNode(text.slice(last, m.index)));
    const span = el("span", "math");
    span.append(renderMathFrag(m[1]));
    parent.append(span);
    last = re.lastIndex;
  }
  if (last < text.length) parent.append(document.createTextNode(text.slice(last)));
}

function plainMath(src) {
  let out = "";
  let i = 0;
  while (i < src.length) {
    const ch = src[i];
    if (ch === "\\") {
      if (i + 1 >= src.length) break;
      const next = src[i + 1];
      if (!/[A-Za-z]/.test(next)) {
        i += 2;
        if (next === "|") out += "‖";
        else if (next === "," || next === ";" || next === " ") out += " ";
        else out += next;
      } else {
        let j = i + 1;
        while (j < src.length && /[A-Za-z]/.test(src[j])) j++;
        const cmd = src.slice(i + 1, j);
        i = j;
        if (cmd === "mathrm" || cmd === "text" || cmd === "operatorname" || cmd === "mathbf") {
          const [arg, nextI] = readMathArg(src, i);
          i = nextI;
          out += arg;
        } else if (cmd === "mathbb") {
          const [arg, nextI] = readMathArg(src, i);
          i = nextI;
          out += [...arg].map((c) => MATH_BB[c] || c).join("");
        } else if (cmd === "mathcal") {
          const [arg, nextI] = readMathArg(src, i);
          i = nextI;
          out += [...arg].map((c) => MATH_CAL[c] || c).join("");
        } else if (cmd === "frac") {
          const [num, n1] = readMathArg(src, i);
          const [den, n2] = readMathArg(src, n1);
          i = n2;
          out += `(${plainMath(num)})/(${plainMath(den)})`;
        } else if (cmd === "sqrt") {
          const [arg, nextI] = readMathArg(src, i);
          i = nextI;
          out += `√(${plainMath(arg)})`;
        } else if (cmd === "hat" || cmd === "bar" || cmd === "tilde") {
          const [arg, nextI] = readMathArg(src, i);
          i = nextI;
          out += plainMath(arg);
        } else if (MATH_FUNCS.has(cmd)) {
          out += cmd;
        } else if (Object.hasOwn(MATH_SYMBOLS, cmd)) {
          out += MATH_SYMBOLS[cmd][0];
        } else {
          out += cmd;
        }
      }
    } else if (ch === "{" || ch === "}") {
      i++;
    } else if (ch === "-") {
      i++;
      out += "−";
    } else {
      i++;
      out += ch;
    }
  }
  return out.replace(/\s+/g, " ").trim();
}

function plainHelpText(raw) {
  const zh = lang === "zh";
  const labels = zh
    ? { D: "定义：", W: "目的：", N: "口径：" }
    : { D: "Def: ", W: "Why: ", N: "Note: " };
  return raw
    .split("\n")
    .filter((line) => line.trim() !== "")
    .map((line) => {
      const m = /^([DWNH]):\s*(.*)$/.exec(line);
      const prefix = m ? (m[1] === "H" ? "" : labels[m[1]]) : "";
      const body = m ? m[2] : line;
      return prefix + body.replace(/\$([^$\n]+)\$/g, (_, expr) => plainMath(expr));
    })
    .join(" ");
}

export function describe(node, description) {
  if (description) {
    node.dataset.help = description;
    if (!["BUTTON", "INPUT", "SELECT", "A"].includes(node.tagName)) node.tabIndex = 0;
    node.setAttribute("aria-description", plainHelpText(description));
  } else {
    delete node.dataset.help;
    node.removeAttribute("aria-description");
  }
}
export function iconButton(id, label, action) {
  const button = btn("", action, "icon-button");
  button.title = label;
  button.setAttribute("aria-label", label);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  use.setAttribute("href", "#icon-" + id);
  svg.append(use);
  button.append(svg);
  return button;
}
export function table(parent, headings, rows) {
  if (!rows.length) return;
  const wrap = el("div", "table-wrap"),
    grid = el("table"),
    header = grid.createTHead().insertRow();
  for (const key of headings) {
    const th = el("th", null, t(key));
    const h = explain(key);
    if (h) describe(th, h);
    header.append(th);
  }
  const body = grid.createTBody();
  for (const values of rows) {
    const tr = body.insertRow();
    values.forEach((v) => {
      const td = tr.insertCell();
      if (v instanceof Node) td.append(v);
      else td.textContent = v ?? "—";
    });
  }
  wrap.append(grid);
  parent.append(wrap);
}
export function disclosure(parent, label) {
  const node = el("details", "compact");
  node.append(el("summary", null, label));
  parent.append(node);
  return node;
}
export function translate() {
  document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  document.querySelectorAll("[data-t]").forEach((n) => (n.textContent = t(n.dataset.t)));
  document.querySelectorAll("[data-ph]").forEach((n) => (n.placeholder = t(n.dataset.ph)));
  document
    .querySelectorAll("[data-label]")
    .forEach((n) => n.setAttribute("aria-label", t(n.dataset.label)));
}

const etagCache = new Map();
export async function api(path, params = new URLSearchParams(), signal) {
  const qs = new URLSearchParams(params).toString();
  const url = "./api/v1/" + path + (qs ? "?" + qs : "");
  const headers = {};
  const cached = etagCache.get(url);
  if (cached) headers["If-None-Match"] = cached.etag;
  const response = await fetch(url, { signal, cache: "no-cache", headers });
  if (response.status === 304 && cached) return structuredClone(cached.value);
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || response.statusText);
  const etag = response.headers.get("ETag");
  if (etag) {
    if (etagCache.size > 160) etagCache.delete(etagCache.keys().next().value);
    etagCache.set(url, { etag, value });
  }
  return structuredClone(value);
}

export function modal(title) {
  $("dialog").classList.remove("inspector");
  $("dialog-title").textContent = title;
  $("dialog-body").replaceChildren();
  if (!$("dialog").open) $("dialog").showModal();
  return $("dialog-body");
}
export function showError(error) {
  if (error?.name === "AbortError") return;
  $("feedback").textContent = t("error") + " · " + error.message;
  $("feedback").hidden = false;
}

function showHelp(event) {
  const target = event.target.closest?.("[data-help]");
  if (!target) return;
  const box = $("help"),
    rect = target.getBoundingClientRect();
  (target.closest("dialog") || document.body).append(box);
  const zh = lang === "zh";
  const tagLabels = zh
    ? { D: "定义", W: "目的", N: "口径" }
    : { D: "Def", W: "Why", N: "Note" };
  const parts = target.dataset.help.split("\n").filter((line) => line.trim() !== "");
  box.replaceChildren();
  let seenContent = false;
  let inNoteSection = false;
  for (const line of parts) {
    const m = /^([DWNH]):\s*(.*)$/.exec(line);
    if (m && m[1] === "H") {
      const head = el("div", "help-head" + (seenContent ? " help-sep" : ""));
      appendMathText(head, m[2]);
      box.append(head);
      seenContent = true;
      inNoteSection = false;
    } else if (m) {
      const kind = m[1];
      const cls =
        "help-row help-row-" +
        kind.toLowerCase() +
        (kind === "N" && seenContent && !inNoteSection ? " help-sep" : "");
      const row = el("div", cls);
      row.append(el("span", "help-tag help-tag-" + kind.toLowerCase(), tagLabels[kind]));
      const body = el("div", "help-body");
      appendMathText(body, m[2]);
      row.append(body);
      box.append(row);
      seenContent = true;
      inNoteSection = kind === "N";
    } else {
      const plain = el("div", "help-plain");
      appendMathText(plain, line);
      box.append(plain);
      seenContent = true;
      inNoteSection = false;
    }
  }
  box.style.left = "0px";
  box.style.top = "0px";
  box.hidden = false;
  box.style.left = Math.max(8, Math.min(rect.left, innerWidth - box.offsetWidth - 8)) + "px";
  box.style.top =
    (rect.bottom + box.offsetHeight + 8 < innerHeight
      ? rect.bottom + 6
      : Math.max(6, rect.top - box.offsetHeight - 6)) + "px";
}
function hideHelp() {
  $("help").hidden = true;
}
for (const event of ["pointerover", "focusin"]) document.addEventListener(event, showHelp);
for (const event of ["pointerout", "focusout", "scroll"])
  document.addEventListener(event, hideHelp, true);
$("close-dialog").onclick = () => $("dialog").close();
$("dialog").onclick = (e) => {
  if (e.target === $("dialog") && !e.target.closest("#dialog-body")) {
    const r = $("dialog").getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)
      $("dialog").close();
  }
};
applyTheme();
