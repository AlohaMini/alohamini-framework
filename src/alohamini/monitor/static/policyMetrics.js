// Metric names can be shared across policies even when their training targets differ.
// Structured format: "D: <definition>\nW: <purpose>[\nN: <scope/weight note>]" with inline $...$ math.
const flow = [
  "D: Conditional flow matching (CFM) velocity MSE $\\mathbb{E}_{t,x_t}[\\|v_\\theta(x_t, t) - u_t\\|_2^2]$ at sampled noise levels $t$.\nW: Measures accuracy of the continuous velocity field transporting noise to demonstration action chunks.",
  "D: 条件流匹配（CFM）在采样噪声时刻 $t$ 下的速度场回归均方误差 $\\mathbb{E}_{t,x_t}[\\|v_\\theta(x_t, t) - u_t\\|_2^2]$。\nW: 衡量连续速度场将噪声输运至示范动作块（action chunk）的拟合精度。",
];
const validFlow = [
  "D: Masked CFM velocity MSE $\\mathbb{E}[\\|v_\\theta(x_t, t) - u_t\\|_2^2]$ evaluated strictly over valid action elements.\nW: Tracks action flow-field accuracy without denominator dilution from padded tails or inactive dimensions.",
  "D: 仅在有效（非填充）动作元素上计算的流匹配速度均方误差 $\\mathbb{E}[\\|v_\\theta(x_t, t) - u_t\\|_2^2]$。\nW: 评估真实动作域上的流场回归精度，避免填充步或无效维度稀释损失尺度。",
];
const perSampleFlow = [
  "D: Per-sample normalized CFM velocity MSE: averages $\\|v_\\theta(x_t, t) - u_t\\|_2^2$ over each sample's valid actions before batch averaging.\nW: Equalizes gradient weight across demonstrations of varying valid length so shorter episodes are not down-weighted.",
  "D: 按样本归一化的流匹配均方误差：先在单样本有效动作上对 $\\|v_\\theta(x_t, t) - u_t\\|_2^2$ 取均值，再对批次求等权平均。\nW: 使不同有效长度的示范享有相同样本权重，防止短序列在梯度更新中被系统性弱化。",
];
const diffusion = [
  "D: Denoising diffusion MSE $\\mathbb{E}_{t,\\epsilon}[\\|\\hat{y}_\\theta(a_t, t) - y\\|_2^2]$ over action sequences, with target $y \\in \\{\\epsilon, a_0\\}$ per configuration.\nW: Tracks conditional denoising accuracy across diffusion timesteps $t$ for action trajectory synthesis.",
  "D: 动作序列去噪扩散均方误差 $\\mathbb{E}_{t,\\epsilon}[\\|\\hat{y}_\\theta(a_t, t) - y\\|_2^2]$，预测目标 $y \\in \\{\\epsilon, a_0\\}$ 由配置决定。\nW: 监测各扩散时间步 $t$ 下的条件去噪精度，刻画轨迹生成模型的拟合收敛情况。",
];
const videoFlow = [
  "D: CFM velocity MSE $\\mathbb{E}[\\|v_\\theta(z_t, t) - u_t^{\\mathrm{vid}}\\|_2^2]$ on noisy latent video features.\nW: Evaluates whether the world-model branch captures spatiotemporal visual dynamics during joint denoising.",
  "D: 加噪视频潜特征上的流速度均方误差 $\\mathbb{E}[\\|v_\\theta(z_t, t) - u_t^{\\mathrm{vid}}\\|_2^2]$。\nW: 检验世界模型分支对时空视觉演化的建模精度，监控视觉表示是否同步收敛。",
];
const weightedVideo = [
  "D: Weighted video-branch flow matching term $\\lambda_{\\mathrm{video}}\\,\\mathcal{L}_{\\mathrm{video}}$ entering the joint objective.\nW: Quantifies the video branch's actual contribution to total loss and gradient budget relative to actions.\nN: Logged after multiplying by the configured weight $\\lambda_{\\mathrm{video}}$.",
  "D: 计入联合目标的视频分支加权流匹配项 $\\lambda_{\\mathrm{video}}\\,\\mathcal{L}_{\\mathrm{video}}$。\nW: 量化视频预测在总损失与梯度预算中的实际占比，用于诊断视觉与动作分支的优化失衡。\nN: 曲线数值已乘以配置权重 $\\lambda_{\\mathrm{video}}$。",
];
const weightedAction = [
  "D: Weighted action-branch flow matching term $\\lambda_{\\mathrm{action}}\\,\\mathcal{L}_{\\mathrm{action}}$ entering the joint objective.\nW: Measures how strongly action denoising drives optimization relative to video prediction.\nN: Logged after multiplying by the configured weight $\\lambda_{\\mathrm{action}}$.",
  "D: 计入联合目标的动作分支加权流匹配项 $\\lambda_{\\mathrm{action}}\\,\\mathcal{L}_{\\mathrm{action}}$。\nW: 量化动作去噪在总目标中的有效驱动力，防止总损失被视频分支主导而掩盖动作欠拟合。\nN: 曲线数值已乘以配置权重 $\\lambda_{\\mathrm{action}}$。",
];
const twoModalities = [
  "D: Joint multimodal flow objective $\\mathcal{L} = \\lambda_{\\mathrm{video}}\\,\\mathcal{L}_{\\mathrm{video}} + \\lambda_{\\mathrm{action}}\\,\\mathcal{L}_{\\mathrm{action}}$.\nW: Optimizes visual-dynamics prediction and action generation jointly; pair with both branch curves to detect modality dominance.",
  "D: 视觉—动作联合流匹配目标 $\\mathcal{L} = \\lambda_{\\mathrm{video}}\\,\\mathcal{L}_{\\mathrm{video}} + \\lambda_{\\mathrm{action}}\\,\\mathcal{L}_{\\mathrm{action}}$。\nW: 协同优化未来视觉演化与动作生成；需对照两条分项曲线，识别是否出现单一模态主导梯度。",
];
const smolFlow = [
  "D: Conditional flow matching MSE $\\mathbb{E}[\\|v_\\theta(a_t, t \\mid o) - (\\epsilon - a)\\|_2^2]$ over valid time steps and learned action dimensions, conditioned on images, instructions, and robot state $o$.\nW: Sole optimization objective for SmolVLA action denoising; inspect per-channel Evaluation MAE to verify physical action accuracy.",
  "D: 以图像、指令与机器人状态 $o$ 为条件的流匹配均方误差 $\\mathbb{E}[\\|v_\\theta(a_t, t \\mid o) - (\\epsilon - a)\\|_2^2]$，仅在有效步与参与训练的动作维度上统计。\nW: SmolVLA 唯一的训练目标，衡量归一化动作流场的去噪精度；物理动作偏差需结合评估页分通道 MAE 核验。",
];
const piFlow = [
  "D: Unweighted action CFM velocity MSE $\\mathbb{E}[\\|v_\\theta(a_t, t) - u_t\\|_2^2]$ prior to applying the flow branch weight.\nW: Tracks raw continuous action-expert denoising fit independently of loss re-weighting.\nN: Average includes padded action dimensions and repeated episode-end actions.",
  "D: 乘以流匹配权重前的动作流速度均方误差 $\\mathbb{E}[\\|v_\\theta(a_t, t) - u_t\\|_2^2]$。\nW: 独立评估连续动作专家的原始去噪拟合度，不受分支权重调整影响。\nN: 均值包含填充动作维度及回合末尾重复帧。",
];
const fastTokens = [
  "D: Autoregressive cross-entropy $-\\frac{1}{T}\\sum_t \\log p_\\theta(c_t \\mid c_{<t}, o)$ over FAST-tokenized demonstration actions.\nW: Measures discrete action-token likelihood, tracking whether the VLM backbone captures multi-modal action distributions.",
  "D: 示范动作经 FAST 编码后的自回归离散词元交叉熵 $-\\frac{1}{T}\\sum_t \\log p_\\theta(c_t \\mid c_{<t}, o)$。\nW: 衡量视觉语言主干对离散动作序列的条件似然，反映多模态动作分布的拟合质量。",
];
const tokenLanguage = [
  "D: Autoregressive cross-entropy $-\\frac{1}{T}\\sum_t \\log p_\\theta(y_t \\mid y_{<t}, x)$ on supervised vision-language text tokens.\nW: Monitors retention of general VLM semantic and instruction-following capabilities during robotic co-training.",
  "D: 视觉语言训练样本上目标文本词元的自回归交叉熵 $-\\frac{1}{T}\\sum_t \\log p_\\theta(y_t \\mid y_{<t}, x)$。\nW: 监测机器人联合训练期间通用视觉语义与指令理解能力是否发生遗忘。",
];
const wallFlow = [
  "D: Clean-action reconstruction MSE $\\mathbb{E}[\\|\\hat{a}_\\theta(a_t, t) - a\\|_2^2]$ over valid action coordinates, where $\\hat{a}_\\theta$ is recovered from predicted flow velocity.\nW: Directly assesses endpoint physical action reconstruction accuracy induced by the flow predictor.",
  "D: 由预测流速度反解洁净动作 $\\hat{a}_\\theta$ 后，在有效动作维度上计算的均方误差 $\\mathbb{E}[\\|\\hat{a}_\\theta(a_t, t) - a\\|_2^2]$。\nW: 直接评估流速度预测在有效自由度上的终点动作还原精度。",
];
const splineDiffusion = [
  "D: Denoising diffusion MSE in B-spline knot and control-point parameter space rather than raw per-frame waypoints.\nW: Tracks low-dimensional smooth trajectory denoising while structurally suppressing high-frequency action jitter.",
  "D: 在 B 样条节点与控制点参数空间（而非逐帧路点）上计算的扩散去噪均方误差。\nW: 衡量低维平滑轨迹参数化的去噪精度，兼具抑制高频动作抖动的归纳偏置。",
];
const cdpDiffusion = [
  "D: Squared denoising error on future actions divided by total trajectory length $H_{\\mathrm{hist}} + H_{\\mathrm{pred}}$.\nW: Tracks future-action denoising under full-trajectory normalization.\nN: Comparable across runs only when history length $H_{\\mathrm{hist}}$ and prediction horizon $H_{\\mathrm{pred}}$ match.",
  "D: 未来动作去噪平方误差之和除以整段轨迹长度（历史步 $H_{\\mathrm{hist}}$ ＋ 预测步 $H_{\\mathrm{pred}}$）。\nW: 在整段轨迹归一化口径下监控未来动作去噪收敛。\nN: 仅当 $H_{\\mathrm{hist}}$ 与 $H_{\\mathrm{pred}}$ 一致时跨实验数值可直接比较。",
];
const ditDiffusion = [
  "D: Noise-prediction squared error $\\|\\hat{\\epsilon}_\\theta - \\epsilon\\|_2^2$ summed over valid action time steps and averaged over samples and dimensions.\nW: Measures DiT action denoiser convergence over valid sequences.\nN: Time steps are summed rather than averaged, so longer valid horizons scale the absolute loss upward.",
  "D: 预测噪声平方误差 $\\|\\hat{\\epsilon}_\\theta - \\epsilon\\|_2^2$ 沿有效时间步求和，再对样本与动作维度取平均。\nW: 监测 DiT 动作去噪器在有效序列上的拟合收敛。\nN: 因沿时间轴求和而非取均，有效序列越长则损失绝对值按比例增大。",
];
const acditDiffusion = [
  "D: Denoising MSE averaged across the model's full action width, including padded dimensions.\nW: Tracks overall denoising fit of the AC-DiT action head.\nN: Episode-end padded time steps are included or masked according to the run's mask configuration.",
  "D: 在模型完整动作宽度（含填充维度）上计算的扩散去噪均方误差。\nW: 跟踪 AC-DiT 动作头的整体去噪拟合进度。\nN: 回合末尾填充时间步是否计入均值取决于掩码配置。",
];
const xActions = [
  "D: Clean-action reconstruction MSE $\\mathbb{E}[\\|\\hat{a}_\\theta(a_t, t) - a\\|_2^2]$ restricted to the dataset's recorded robot action dimensions.\nW: Measures physical action reconstruction from noisy inputs without padded-dimension dilution.",
  "D: 仅在数据集记录的机器人动作维度上计算的去噪动作均方误差 $\\mathbb{E}[\\|\\hat{a}_\\theta(a_t, t) - a\\|_2^2]$。\nW: 直接衡量加噪输入到物理动作的还原精度，不受填充通道干扰。",
];

const shared = {
  loss_flow: flow,
  loss_diffusion: diffusion,
  loss_fast: fastTokens,
  loss_vlm: tokenLanguage,
  loss_l1: [
    "D: Mean absolute reconstruction error $\\frac{1}{N}\\sum |\\hat{a} - a|$ over valid action elements in the training representation.\nW: Primary action regression fidelity metric; more robust to isolated outlier frames than squared $L_2$ loss.",
    "D: 在有效动作元素上计算的预测与示范平均绝对误差 $\\frac{1}{N}\\sum |\\hat{a} - a|$（训练表示空间）。\nW: 核心动作重建精度指标；相较 $L_2$ 均方误差对偶发离群帧更具鲁棒性。",
  ],
  loss_kl: [
    "D: Unweighted Kullback–Leibler divergence $D_{\\mathrm{KL}}(q_\\phi(z \\mid a, s) \\parallel \\mathcal{N}(0, I))$ of the CVAE latent posterior.\nW: Monitors latent capacity: values collapsing near $0$ signal posterior collapse (ignored latent), whereas divergence degrades prior sampling at inference.\nN: Logged before multiplying by $\\beta$; pair with action $L_1$ loss.",
    "D: CVAE 编码器潜变量后验与标准正态先验间的散度 $D_{\\mathrm{KL}}(q_\\phi(z \\mid a, s) \\parallel \\mathcal{N}(0, I))$（加权前）。\nW: 监控潜空间信息容量：趋近 $0$ 提示后验坍塌（潜变量被忽略），过大则导致推理阶段先验采样失配。\nN: 数值未乘以权重 $\\beta$，需结合动作 $L_1$ 损失判断重建与正则权衡。",
  ],
  loss_kl_weighted: [
    "D: Effective KL regularization contribution $\\beta_t\\,D_{\\mathrm{KL}}(q_\\phi(z \\mid a, s) \\parallel \\mathcal{N}(0, I))$ at step weight $\\beta_t$.\nW: Reveals whether KL annealing dominates total gradients relative to action reconstruction $L_1$.",
    "D: 当前步权重 $\\beta_t$ 下的有效 KL 正则项 $\\beta_t\\,D_{\\mathrm{KL}}(q_\\phi(z \\mid a, s) \\parallel \\mathcal{N}(0, I))$。\nW: 量化潜变量正则项在总损失与梯度中的实际权重，防止 KL 退火压制动作重建。",
  ],
  loss_classification: [
    "D: Unweighted cross-entropy $-\\sum y_c \\log p_c$ across configured discrete action heads over valid time steps.\nW: Tracks classification fit for discrete actuators (e.g., gripper state or mode flags) independently of branch weight.",
    "D: 在有效时间步上计算的离散动作分类头交叉熵 $-\\sum y_c \\log p_c$（加权前）。\nW: 独立评估离散控制量（如夹爪开关、模式切换）的分类拟合精度，不受分支权重影响。",
  ],
  loss_classification_weighted: [
    "D: Weighted discrete-action cross-entropy $\\lambda_{\\mathrm{cls}}\\,\\mathcal{L}_{\\mathrm{cls}}$ entering the joint objective.\nW: Quantifies the discrete head's gradient share alongside continuous action $L_1$ and KL terms.",
    "D: 计入总目标的加权离散动作交叉熵 $\\lambda_{\\mathrm{cls}}\\,\\mathcal{L}_{\\mathrm{cls}}$。\nW: 量化离散分类分支在总目标中的梯度占比，用于平衡连续与离散动作优化。",
  ],
  loss_video: videoFlow,
  loss_action: flow,
  loss_video_weighted: weightedVideo,
  loss_action_weighted: weightedAction,
  joints_loss: xActions,
  loss_mse: [
    "D: Coordinate-weighted time-domain CFM velocity MSE against target $u_t = a - \\epsilon$ over valid elements.\nW: Measures point-wise temporal regression accuracy of the predicted action velocity field.",
    "D: 在有效动作维度与时间步上，预测流速度对目标 $u_t = a - \\epsilon$ 的加权均方误差。\nW: 衡量动作流速度在逐帧时域上的回归精度。",
  ],
  loss_freq: [
    "D: Weighted complex-magnitude spectral error $\\|\\mathcal{F}(\\hat{v}) - \\mathcal{F}(u)\\|$ via temporal real FFT ($\\mathrm{rFFT}$) on complete action chunks.\nW: Penalizes both frequency-amplitude distortion and temporal phase shift (misaligned motion peaks) that point-wise MSE misses.",
    "D: 对完整动作块沿时间轴作实傅里叶变换（$\\mathrm{rFFT}$），计算复频谱系数差模 $\\|\\mathcal{F}(\\hat{v}) - \\mathcal{F}(u)\\|$ 的加权均值。\nW: 同时约束频谱幅值与时间相位对齐，捕捉逐帧 MSE 难以区分的峰值时移与高频失真。",
  ],
  loss_score: [
    "D: MSE $\\mathbb{E}[(\\hat{s}_k - \\mathrm{MAE}(\\hat{a}^{(k)}, a))^2]$ between each candidate's predicted score and its empirical action MAE.\nW: Verifies calibration of the candidate-scoring head used to select the best trajectory at inference.",
    "D: 各候选动作预测评分 $\\hat{s}_k$ 与其相对示范实测 $\\mathrm{MAE}(\\hat{a}^{(k)}, a)$ 间的均方误差。\nW: 检验候选排序头的误差估计校准度，确保推理阶段能选出最优候选轨迹。",
  ],
  losses_after_forward: [
    "D: Unmasked flow velocity MSE averaged across the entire action window, including post-episode padded steps.\nW: Reference baseline for padding audit; subtracting the masked mean isolates error coming solely from padded tails.",
    "D: 在整个动作窗口（含回合结束后填充时间步）上求平均的原始流速度均方误差。\nW: 用于填充审计的对照基线；减去掩码后均值即可分离填充尾部对整体误差的贡献。",
  ],
  losses_after_in_ep_bound: [
    "D: Flow MSE with padded time-step errors zeroed out, still divided by the full window size.\nW: Exposes denominator dilution: batches with heavier episode-tail padding appear artificially lower at identical valid-action error.",
    "D: 将填充时间步的平方误差置零后，仍按完整窗口尺寸求平均的流速度误差。\nW: 揭示分母稀释效应：即便有效动作误差不变，填充比例更高的批次也会呈现人为偏低的均值。",
  ],
  losses_after_rm_padding: [
    "D: Mean flow error after trimming action dimensions, averaged over the full window.\nW: Masking sanity check confirming action-dimension selection is consistent (matches masked-step mean when learned dims are pre-selected).",
    "D: 截取有效动作维度后的流速度平均误差。\nW: 掩码口径一致性核验：当训练器已预先筛选参与训练的动作维度时，其值与填充置零均值相等。",
  ],
  active_action_dims: [
    "D: Batch-averaged count of valid $(\\text{step}, \\text{dim})$ action entries per sample.\nW: Tracks effective supervision density per batch; drops indicate heavier episode-tail padding and higher gradient variance.",
    "D: 单样本内有效（时间步，动作维度）元素总数的批次均值。\nW: 监控每步实际参与反传的有效监督量；数值骤降意味着截断/填充增多，梯度估计方差上升。",
  ],
  wm_loss: [
    "D: Feature-space MAE $\\|\\hat{z}_{t+k} - z_{t+k}\\|_1$ between predicted future visual latents and video-encoder targets over valid frames.\nW: Evaluates whether the auxiliary world model accurately anticipates action-conditioned visual dynamics.",
    "D: 预测未来视觉潜特征与视频编码器目标特征在有效帧上的平均绝对误差 $\\|\\hat{z}_{t+k} - z_{t+k}\\|_1$。\nW: 评估世界模型分支预测动作所引发视觉演化的能力，验证表征前瞻性。",
  ],
  local_nll: [
    "D: Negative log likelihood of the action given the next latent.\nW: Measures local intent decoding.",
    "D: 给定下一帧潜表示的动作负对数似然。\nW: 衡量局部意图解码。",
  ],
  goal_nll: [
    "D: Negative log likelihood of actions conditioned on goal intent.\nW: Tracks goal-conditioned decoding.",
    "D: 目标意图条件下的动作负对数似然。\nW: 衡量目标条件动作解码。",
  ],
  sadl_loss: [
    "D: Squared positive log demand to supply gap.\nW: Measures the encoder supply deficit before weighting.",
    "D: 特征需求与供给的对数差取正后平方。\nW: 衡量加权前的编码器供给缺口。",
  ],
  loss_z: ["D: Visual latent denoising loss.\nW: Measures prediction of future observations.", "D: 视觉潜表示去噪损失。\nW: 衡量未来观测预测误差。"],
  loss_a: ["D: Action velocity loss over active U80 slots.\nW: Tracks motion prediction accuracy.", "D: 有效 U80 动作维度的流速度损失。\nW: 衡量动作预测精度。"],
  loss_skip: ["D: Skip-head loss on future visual latents.\nW: Tracks longer-horizon visual prediction.", "D: 跳步预测头的未来视觉潜表示损失。\nW: 衡量较长时间跨度的预测精度。"],
  prediction_loss: [
    "D: Latent transition MSE $\\|\\hat{z}_{t+1} - z_{t+1}\\|_2^2$ between predicted and encoded next-observation representations over valid transitions.\nW: Measures single-step latent dynamics consistency for anticipating visual consequences of actions.",
    "D: 基于历史观测与动作预测下一观测潜表示，与编码器目标在有效转移上的均方误差 $\\|\\hat{z}_{t+1} - z_{t+1}\\|_2^2$。\nW: 衡量潜空间动力学模型对动作后果的前向预测一致性。",
  ],
  sigreg_loss: [
    "D: SIGReg isotropic Gaussianity regularizer measuring divergence of random 1D projections of visual latents from $\\mathcal{N}(0, 1)$.\nW: Prevents representation collapse in non-contrastive world models without requiring negative sample pairs.",
    "D: SIGReg 正则损失，度量视觉潜表示在随机一维投影方向上的分布与标准正态 $\\mathcal{N}(0, 1)$ 的偏离。\nW: 在无需对比负样本对的前提下防止潜表示坍塌，保持特征各向同性与信息秩。",
  ],
  ce_loss: [
    "D: Weighted cross-entropy (with optional logit penalty) over supervised discrete action or reasoning tokens.\nW: Tracks autoregressive token-prediction fit across discrete control and chain-of-thought supervision.",
    "D: 有监督离散动作词元或推理文本词元的加权交叉熵（按配置含 logit 正则项）。\nW: 监测自回归词元分支对离散控制或推理链目标的拟合收敛。",
  ],
  loss_text: [
    "D: Unweighted cross-entropy (with configured logit penalty) on supervised text tokens prior to branch weighting.\nW: Monitors text-branch language modeling fit independently of its objective weight.",
    "D: 有监督文本词元的交叉熵（含配置的 logit 正则项），乘以分支权重前的原始值。\nW: 独立监测文本分支的语言拟合质量，不受总目标中分支权重缩放的影响。",
  ],
  seq_wise_loss: [
    "D: Weighted sequence-level MoE load-balancing penalty for uneven token routing across experts.\nW: Prevents expert collapse and routing starvation so sparse mixture-of-experts capacity remains utilized.",
    "D: 序列级 MoE 路由负载均衡惩罚项（已乘均衡权重），惩罚词元在各专家间分配不均。\nW: 防止专家坍塌或路由饥饿，维持稀疏混合专家网络的实际有效容量。",
  ],
  router_z_loss: [
    "D: Weighted squared log-sum-exp penalty $\\lambda_z\\,\\mathbb{E}[(\\log\\,\\sum_e\\,\\exp(r_e))^2]$ on MoE router logits $r$.\nW: Bounds router logit scale to prevent softmax saturation and mixed-precision numerical instability.",
    "D: 对 MoE 路由器 logits $r$ 施加的加权平方 $\\mathrm{LSE}$ 惩罚 $\\lambda_z\\,\\mathbb{E}[(\\log\\,\\sum_e\\,\\exp(r_e))^2]$。\nW: 约束路由打分尺度，防止 softmax 饱和及混合精度下的数值溢出。",
  ],
  depth_loss: [
    "D: Unweighted Smooth $L_1$ distillation loss between current-observation features and depth-teacher representations.\nW: Measures 3D geometric alignment of the current scene encoder prior to branch weighting.",
    "D: 当前观测预测特征与深度教师模型特征间的平滑 $L_1$ 蒸馏损失（加权前）。\nW: 衡量当前视觉编码器对三维场景几何结构的对齐程度。",
  ],
  future_depth_loss: [
    "D: Unweighted Smooth $L_1$ loss predicting depth-teacher features of future observations.\nW: Assesses whether visual representations internalize future 3D scene geometry evolution.",
    "D: 预测未来观测对应深度教师特征的平滑 $L_1$ 损失（加权前）。\nW: 评估模型对未来三维场景几何演化的前瞻表征能力。",
  ],
  future_video_loss: [
    "D: Feature distillation loss between predicted future visual features and video-teacher representations.\nW: Tracks alignment of predicted temporal visual dynamics with the pretrained video teacher.",
    "D: 预测未来视觉特征与视频教师模型未来特征间的特征对齐损失。\nW: 检验时间演化视觉表征与预训练视频教师的一致性。",
  ],
  current_video_loss: [
    "D: Patch-level feature alignment loss between current image patches and video-teacher patch features.\nW: Anchors local spatial semantics of the current frame to the pretrained video teacher.",
    "D: 当前图像块（patch）预测特征与视频教师对应局部特征间的对齐损失。\nW: 约束当前帧的局部空间语义，防止微调过程偏离预训练视频教师表征。",
  ],
  loss_vq_reconstruction: [
    "D: Action-chunk MAE $\\|\\hat{a}_{\\mathrm{vq}} - a\\|_1$ after encoding, residual vector quantization, and decoding.\nW: Quantifies discretization distortion of the VQ codebook and decoder, setting a floor on downstream policy accuracy.",
    "D: 示范动作块经编码、残差向量量化与解码后的重建平均绝对误差 $\\|\\hat{a}_{\\mathrm{vq}} - a\\|_1$。\nW: 量化离散码本与解码器的信息保真度，直接决定下游策略可执行精度的下界。",
  ],
  loss_vq_commitment: [
    "D: Sum of VQ commitment losses $\\sum_\\ell \\|\\mathrm{sg}[e_\\ell] - z_\\ell\\|_2^2$ across codebook levels (before $\\times 5$ weight).\nW: Pulls encoder latents toward assigned codebook centroids to prevent unbounded latent drift.",
    "D: 各级码本量化承诺损失之和 $\\sum_\\ell \\|\\mathrm{sg}[e_\\ell] - z_\\ell\\|_2^2$（乘以总目标系数 $5$ 之前）。\nW: 约束编码器输出紧贴分配码字中心，防止潜表示无界漂移导致量化失稳。",
  ],
  loss_code_classification: [
    "D: Weighted sum of primary and residual focal losses for predicting demonstration VQ code indices.\nW: Measures discrete multi-modal action selection accuracy prior to continuous offset correction.",
    "D: 预测示范动作一级与二级码字的加权焦点损失（focal loss）之和。\nW: 衡量策略在连续偏移修正前选择正确离散动作模态的能力。",
  ],
  loss_primary_code: [
    "D: Unweighted focal loss for predicting level-1 (coarse) VQ codebook indices.\nW: Tracks macro action-mode classification under imbalanced discrete code frequencies.",
    "D: 预测一级粗粒度码字的焦点损失（加权前）。\nW: 在码字频次不均衡条件下监测宏观动作模态的分类拟合度。",
  ],
  loss_secondary_code: [
    "D: Unweighted focal loss for predicting level-2 (residual) VQ codebook indices.\nW: Tracks fine-grained discrete residual refinement conditioned on coarse code selection.",
    "D: 预测二级残差码字的焦点损失（加权前）。\nW: 衡量在一级粗编码基础上的细粒度离散残差拟合精度。",
  ],
  loss_offset: [
    "D: Unweighted MAE $\\|(\\hat{a}_{\\mathrm{vq}} + \\Delta\\hat{a}) - a\\|_1$ after adding the continuous residual offset.\nW: Quantifies final continuous action fidelity; compare with decoded action MAE to verify offset gain.",
    "D: 解码动作叠加预测连续偏移量后与示范的平均绝对误差 $\\|(\\hat{a}_{\\mathrm{vq}} + \\Delta\\hat{a}) - a\\|_1$（加权前）。\nW: 评估最终连续动作精度；与解码动作 MAE 对照即可量化连续偏移头的修正收益。",
  ],
  equal_primary_code_rate: [
    "D: Exact-match rate of sampled level-1 VQ codes against demonstration codes.\nW: Directly monitors top-1 coarse action-mode recovery (higher indicates sharper mode selection).",
    "D: 采样一级码字与示范真实分配码字的精确匹配率。\nW: 直观监测粗粒度动作模态的 Top-1 恢复率，越高表示模态判别越清晰。",
  ],
  equal_secondary_code_rate: [
    "D: Exact-match rate of sampled level-2 residual VQ codes against demonstration codes.\nW: Tracks fine-grained discrete refinement accuracy on top of primary codes.",
    "D: 采样二级残差码字与示范真实残差码字的精确匹配率。\nW: 衡量细粒度离散残差码字的准确命中水平。",
  ],
  mean_batch_distinct_codes: [
    "D: Microbatch-averaged count of unique codes activated per level, summed across codebook levels.\nW: Primary detector of VQ codebook collapse — sharp drops signal dead codes and reduced action expressivity.",
    "D: 编码器在各级码本中激活的不同码字数之和（按微批次取均值）。\nW: 诊断 VQ 码本坍塌的核心指标：数值骤降提示大量码字失活、动作表征能力退化。",
  ],
  mean_batch_distinct_combinations: [
    "D: Microbatch-averaged count of distinct $(\\text{primary}, \\text{secondary})$ code pairs assigned to action chunks.\nW: Tracks effective combinatorial vocabulary utilization across sampled actions at fixed batch size.",
    "D: 微批次内动作块使用的不同（一级，二级）码字组合数的均值。\nW: 在相同批大小下衡量组合码本的有效利用率，辅助排查编码退化。",
  ],
  vq_action_error: [
    "D: MAE $\\|\\hat{a}_{\\mathrm{vq}} - a\\|_1$ of actions decoded from sampled codes prior to continuous offset addition.\nW: Isolates discrete code-selection and codebook decoding error from continuous offset regression.",
    "D: 仅由采样码字解码（未叠加偏移量）所得动作与示范的平均绝对误差 $\\|\\hat{a}_{\\mathrm{vq}} - a\\|_1$。\nW: 将离散码字选择与解码误差同连续偏移回归误差解耦，定位主要误差来源。",
  ],
  action_mse_error: [
    "D: MSE $\\|(\\hat{a}_{\\mathrm{vq}} + \\Delta\\hat{a}) - a\\|_2^2$ of offset-corrected actions against demonstrations.\nW: Penalizes large action deviations quadratically, exposing heavy-tail spikes hidden by corrected MAE.",
    "D: 偏移修正后动作与示范动作的均方误差 $\\|(\\hat{a}_{\\mathrm{vq}} + \\Delta\\hat{a}) - a\\|_2^2$。\nW: 通过平方放大显著偏差，用于暴露被修正后 MAE 掩盖的大幅单步误差。",
  ],
  mean_batch_max_action_error: [
    "D: Microbatch-averaged worst-case error $\\mathbb{E}_{\\mathcal{B}}[\\max_{i \\in \\mathcal{B}} |\\hat{a}_i - a_i|]$ across corrected action values.\nW: Tracks $L_\\infty$ tail error bounds critical for catching extreme joint spikes that jeopardize safe rollout.",
    "D: 各微批次内修正后动作最大绝对误差的均值 $\\mathbb{E}_{\\mathcal{B}}[\\max_{i \\in \\mathcal{B}} |\\hat{a}_i - a_i|]$。\nW: 监控 $L_\\infty$ 极端误差上界，及早发现可能引发机械臂突跳的局部最坏偏差。",
  ],
};
shared.offset_action_error = shared.loss_offset;

const xiaomiL1 = [
  "D: Winner-takes-all best-of-$K$ candidate action error $\\mathbb{E}[\\min_k\\,\\mathrm{MAE}(\\hat{a}^{(k)}, a)]$.\nW: Evaluates multi-modal coverage by requiring at least one generated candidate trajectory to closely match the demonstration.",
  "D: 胜者通吃（Best-of-$K$）候选动作最小误差的样本均值 $\\mathbb{E}[\\min_k\\,\\mathrm{MAE}(\\hat{a}^{(k)}, a)]$。\nW: 衡量多候选策略对多模态示范的覆盖精度，确保候选集中至少存在一条紧贴示范的轨迹。",
];
const piKi = [
  "D: Weighted joint objective combining continuous action flow matching, FAST action-token cross-entropy, and (when enabled) VLM text cross-entropy.\nW: Trains continuous motor control alongside discrete token semantics under knowledge insulation.",
  "D: 动作流匹配、FAST 动作词元交叉熵与（启用时）视觉语言文本交叉熵的加权联合目标。\nW: 在知识隔离（KI）框架下兼顾连续动作控制精度与通用视觉语言语义保持。",
];
const piFlowObjective = [
  "D: Weighted action CFM velocity MSE $\\lambda_{\\mathrm{flow}}\\,\\mathbb{E}[\\|v_\\theta(a_t, t) - u_t\\|_2^2]$.\nW: Sole optimization objective of the flow recipe, directly driving continuous action-chunk denoising.\nN: Average includes padded action dimensions and repeated episode-end actions.",
  "D: 加权动作流匹配均方误差 $\\lambda_{\\mathrm{flow}}\\,\\mathbb{E}[\\|v_\\theta(a_t, t) - u_t\\|_2^2]$。\nW: 流匹配方案的唯一优化目标，直接驱动连续动作块的去噪拟合。\nN: 均值包含填充动作维度及回合末尾重复帧。",
];
const piRecipes = [
  "D: Recipe-dependent objective: continuous action flow MSE (flow), or weighted flow + FAST action tokens + optional VLM text tokens (ki).\nW: Tracks overall optimization progress; inspect component curves to verify which recipe branches are active.",
  "D: 随配方切换的总目标：流匹配配方（flow）为动作流速度误差；知识隔离配方（ki）为流匹配、FAST 词元与可选文本词元的加权和。\nW: 监控整体收敛，并通过分项曲线核对当前激活的训练分支。",
];

const openvlaActionCE = [
  "D: Autoregressive cross-entropy on the quantized action coordinates and the end-of-sequence token.\nW: Tracks how well the model predicts the demonstrated action from the image and instruction.",
  "D: 对量化后的各动作坐标和序列结束词元计算自回归交叉熵。\nW: 衡量模型根据图像和指令预测示范动作的准确程度。",
];

const timestepWeightedFlow = [
  "D: Sum of noise-timestep-weighted flow matching losses for latent video features and actions.\nW: Optimizes coupled visual-action denoising; inspect both branches to attribute changes to vision or control.",
  "D: 视频潜特征与动作流匹配误差之和（两项均含噪声时间步加权）。\nW: 联合优化时空视觉与动作去噪；对照两项分曲线可定位损失变化源于视觉还是控制分支。",
];

const timestepWeightedVideo = [
  "D: Noise-timestep-weighted CFM velocity error on latent video features.\nW: Tracks visual-branch denoising accuracy across sampled noise levels.",
  "D: 按噪声时间步加权的视频潜特征流速度预测误差。\nW: 监测视觉分支在不同采样噪声水平下的去噪精度。",
];

const timestepWeightedAction = [
  "D: Noise-timestep-weighted CFM velocity error over valid action values.\nW: Tracks the action branch's direct denoising contribution to the joint objective.",
  "D: 在有效动作值上按噪声时间步加权的流速度预测误差。\nW: 衡量动作去噪分支在联合目标中的直接误差贡献。",
];

const objectives = {
  acdit: acditDiffusion,
  act: [
    "D: CVAE objective $\\mathcal{L}_{\\mathrm{L1}} + \\beta\\,D_{\\mathrm{KL}}$ during training (when VAE is enabled); validation reports action reconstruction $\\mathcal{L}_{\\mathrm{L1}}$.\nW: Balances demonstration action fidelity against latent-space regularity required for test-time prior sampling.",
    "D: 动作重建 $L_1$ 损失，启用变分编码器时训练加计 $\\beta\\,D_{\\mathrm{KL}}$；验证阶段仅统计动作重建 $L_1$。\nW: 在动作重建精度与潜空间先验正则化之间取得平衡，保障测试时先验采样的泛化性。",
  ],
  am_act: [
    "D: Continuous reconstruction and optional classification. Training can add KL and weighted reconstruction at the prior mean.\nW: Compare validation action errors separately from the training penalties.",
    "D: 连续动作重建和可选分类损失。训练时可加入 KL 正则与先验均值重建项。\nW: 验证损失只衡量配置的推理路径在各样本上的动作误差。",
  ],
  bspline: splineDiffusion,
  cdp: cdpDiffusion,
  cosmos3_nano: twoModalities,
  cosmos3_edge: twoModalities,
  diffusion,
  dit_policy: ditDiffusion,
  dm05: validFlow,
  dreamzero: timestepWeightedFlow,
  eo1: [
    "D: Weighted action flow matching objective $\\lambda_{\\mathrm{flow}}\\,\\mathcal{L}_{\\mathrm{flow}}$.\nW: Drives continuous action denoising; compare with the unweighted flow component to separate scale from convergence.",
    "D: 加权动作流匹配总目标 $\\lambda_{\\mathrm{flow}}\\,\\mathcal{L}_{\\mathrm{flow}}$。\nW: 驱动连续动作去噪优化；对照未加权流匹配分项可排除权重系数对误差尺度的影响。",
  ],
  evo1: validFlow,
  fastwam: twoModalities,
  fineart_vla: [
    "D: Weighted sum of active continuous action flow, VLM text-token, and FAST action-token losses.\nW: Tracks unified multimodal co-training; inspect unweighted branch curves to diagnose per-head convergence.",
    "D: 启用的连续动作流匹配、文本词元与 FAST 动作词元损失的加权和。\nW: 监控多模态联合训练的总体收敛，结合各未加权分项排查单分支欠拟合。",
  ],
  g05: [
    "D: Sum of enabled continuous action flow and autoregressive token-prediction losses (discrete actions or reasoning text).\nW: Balances low-level continuous control against high-level discrete action / chain-of-thought modeling.",
    "D: 启用的连续动作流匹配与自回归词元预测（离散动作或推理文本）损失之和。\nW: 协同监测底层连续控制与高层离散动作／推理链的联合优化。",
  ],
  gr00t_n17: validFlow,
  hyvla05: perSampleFlow,
  jam: [
    "D: Weighted sum of action, transition, motion and representation losses.\nW: Compare the component curves to identify which objective drives the change.",
    "D: 动作、状态转移、运动对齐和表征正则等损失的加权和。\nW: 对照各分项曲线可判断总损失变化的来源。",
  ],
  just_action: [
    "D: Sum of weighted action denoising and future visual feature losses.\nW: Tracks action learning together with the ability to anticipate visual changes.",
    "D: 加权动作去噪损失与未来视觉特征预测损失之和。\nW: 同时反映动作学习和视觉变化预测的进展。",
  ],
  dpc_wam: ["D: Sum of latent, action and skip-head losses.\nW: Tracks joint world and action learning.", "D: 视觉、动作和跳步预测损失之和。\nW: 衡量世界模型与动作的联合学习。"],
  intact: [
    "D: Latent prediction, SIGReg and intent-conditioned action likelihood with optional SADL.\nW: Tracks world-model and action training.",
    "D: 潜表示预测、SIGReg、意图动作似然及可选 SADL 的总损失。\nW: 衡量世界模型与动作解码的联合训练。",
  ],
  lewm: [
    "D: Latent world-model objective (plus the configured SADL loss when enabled) $\\mathcal{L}_{\\mathrm{pred}} + \\lambda\\,\\mathcal{L}_{\\mathrm{SIGReg}}$.\nW: Jointly optimizes next-observation latent prediction while preventing representation collapse via isotropic Gaussian regularization.",
    "D: 潜空间世界模型目标（开启 SADL 时另加加权供给损失）$\\mathcal{L}_{\\mathrm{pred}} + \\lambda\\,\\mathcal{L}_{\\mathrm{SIGReg}}$。\nW: 协同优化下一观测潜表示预测与各向同性高斯正则化，避免特征坍塌。",
  ],
  lingbot_va: timestepWeightedFlow,
  lingbot_vla_v2: [
    "D: Action flow matching plus MoE router regularizers and enabled depth/video teacher alignment losses.\nW: Jointly tracks motor-control accuracy, sparse-expert routing health, and 3D/temporal representation distillation.",
    "D: 动作流匹配、MoE 路由正则项及已启用深度／视频教师对齐项的联合目标。\nW: 综合监测动作控制拟合、稀疏专家负载均衡及三维／时序视觉蒸馏效果。",
  ],
  longwam: twoModalities,
  multi_task_dit: [
    "D: Action denoising objective configured as either diffusion MSE or conditional flow matching.\nW: Tracks multi-task action head convergence under the run's selected generative formulation.",
    "D: 按运行配置选定的扩散去噪或条件流匹配动作目标。\nW: 监测多任务 DiT 动作头在所选生成范式下的拟合收敛。",
  ],
  openvla: openvlaActionCE,
  openwam: twoModalities,
  pi0: piFlowObjective,
  pi05: piRecipes,
  pi0_fast: fastTokens,
  smolvla: smolFlow,
  spirit: validFlow,
  vla_jepa: [
    "D: Action flow matching plus weighted future visual-feature prediction loss when the world model is enabled.\nW: Couples direct motor denoising with predictive visual dynamics representation learning.",
    "D: 动作流匹配损失；启用世界模型时加计未来视觉特征预测的加权损失。\nW: 将动作去噪与未来视觉动态表征学习耦合，衡量两者的协同收敛。",
  ],
  vqbet: [
    "D: Stage-1 codebook loss $\\mathcal{L}_{\\mathrm{recon}} + 5\\,\\mathcal{L}_{\\mathrm{commit}}$; Stage-2 policy loss combining weighted code focal classification and offset $L_1$.\nW: Tracks representation discretization quality in Stage 1 and downstream discrete-plus-residual policy accuracy in Stage 2.",
    "D: 码本阶段为 $\\mathcal{L}_{\\mathrm{recon}} + 5\\,\\mathcal{L}_{\\mathrm{commit}}$；策略阶段为加权码字焦点分类与连续偏移 $L_1$ 之和。\nW: 第一阶段监控动作离散化保真度，第二阶段监控策略模态选择与连续修正精度。",
  ],
  wall_oss_05: wallFlow,
  xiaomi_robotics1: [
    "D: Composite objective $\\mathcal{L} = 0.5\\,\\mathcal{L}_{\\mathrm{mse}} + \\lambda_{\\mathrm{freq}}\\,\\mathcal{L}_{\\mathrm{freq}} + 0.5\\,\\mathcal{L}_{\\mathrm{L1}} + 0.5\\,\\mathcal{L}_{\\mathrm{score}}$.\nW: Jointly optimizes time/frequency flow fidelity, best-of-$K$ candidate coverage, and inference-time candidate ranking.",
    "D: 复合目标 $\\mathcal{L} = 0.5\\,\\mathcal{L}_{\\mathrm{mse}} + \\lambda_{\\mathrm{freq}}\\,\\mathcal{L}_{\\mathrm{freq}} + 0.5\\,\\mathcal{L}_{\\mathrm{L1}} + 0.5\\,\\mathcal{L}_{\\mathrm{score}}$。\nW: 协同优化时域／频域流场精度、多候选轨迹覆盖度及推理排序校准。",
  ],
  xvla: xActions,
};

const cosmosComponents = {
  loss_video: [
    "D: Unweighted CFM velocity MSE on noisy video features (conditioning frames incur zero error yet remain in the denominator).\nW: Tracks raw video-branch denoising accuracy prior to branch weighting.",
    "D: 加噪视频特征上的未加权流速度均方误差（条件帧误差记零但计入均值分母）。\nW: 独立评估视频分支在乘以权重前的去噪预测精度。",
  ],
  loss_action: [
    "D: Unweighted CFM velocity MSE on recorded action dimensions (conditioning actions incur zero error yet remain in the denominator).\nW: Measures action-branch denoising convergence independently of branch weighting.\nN: Compare across runs under identical conditioning masks and normalization scales.",
    "D: 在实际记录的动作维度上计算的未加权流速度均方误差（条件动作误差记零但计入均值分母）。\nW: 独立评估动作分支在加权前的去噪收敛情况。\nN: 跨实验比较需保持条件掩码与归一化尺度一致。",
  ],
};
const overrides = {
  acdit: { loss_diffusion: acditDiffusion },
  am_act: {
    loss_kl: [
      "D: Mean per-sample KL from the posterior to the configured prior, summed over latent coordinates before free bits or weighting.\nW: Check how much the two distributions differ alongside the two action errors.",
      "D: 对后验与所选先验的逐维 KL 求和后按样本平均，未应用自由比特或加权。\nW: 结合先验和后验的动作误差判断分布差异。",
    ],
    loss_kl_weighted: [
      "D: KL contribution after the optional per-coordinate floor and warmup.\nW: Compare the effective penalty with reconstruction during training.",
      "D: 先应用可选的逐维下限，再乘以当前预热权重得到的 KL 项。\nW: 用于比较训练中正则项和重建项的大小。",
    ],
    loss_prior_reconstruction_weighted: [
      "D: Weighted action reconstruction with the visual prior mean, including enabled classification terms.\nW: Tracks the auxiliary training contribution from the inference path.",
      "D: 使用视觉先验均值重建动作的加权损失，含启用的分类项。\nW: 衡量先验路径对训练目标的贡献。",
    ],
    prior_mean_l1: [
      "D: Validation action L1 at the prior mean in training units.\nW: Measures reconstruction using only conditions available at inference.",
      "D: 用先验均值解码的验证集连续动作 L1，单位与训练相同。\nW: 衡量仅凭推理时可用条件重建动作的误差。",
    ],
    posterior_mean_l1: [
      "D: Validation action L1 at the posterior mean with access to demonstration actions.\nW: Compare with prior mean L1 to diagnose reliance on future targets.",
      "D: 后验读取示范动作后，以后验均值解码的验证集连续动作 L1。\nW: 与先验均值 L1 对比，检查对未来标签的依赖。",
    ],
    latent_eval_kl: [
      "D: Validation KL summed over latent coordinates and averaged over samples, before regularization weights.\nW: Measures posterior and prior agreement on held-out examples.",
      "D: 验证集逐维 KL 之和的样本平均值，未加权。\nW: 衡量留出样本上的先验与后验差异。",
    ],
    loss_l1: [
      "D: Weighted $L_1$ reconstruction error over learned continuous action dimensions (aggregated by configured action-group weights).\nW: Tracks continuous joint-control accuracy while respecting relative group priorities.",
      "D: 参与训练的连续动作维度上的 $L_1$ 重建误差（配置动作分组时按组权重加权合并）。\nW: 衡量连续关节动作重建精度，并反映各动作分组的优化优先级。",
    ],
  },
  bspline: { loss_diffusion: splineDiffusion },
  cdp: { loss_diffusion: cdpDiffusion },
  cosmos3_nano: cosmosComponents,
  cosmos3_edge: cosmosComponents,
  dit_policy: { loss_diffusion: ditDiffusion },
  dm05: { loss_flow: validFlow },
  dreamzero: { video: timestepWeightedVideo, action: timestepWeightedAction },
  jam: {
    action: [
      "D: Action-head loss on valid demonstration targets under the selected action protocol.\nW: Tracks how closely predicted commands match the recorded actions.",
      "D: 按所选动作协议对有效示范目标计算的动作头损失。\nW: 衡量预测指令与记录动作的吻合程度。",
    ],
    world_transition: [
      "D: Latent velocity error between consecutive observations given the recorded actions.\nW: Tracks how well the world model predicts the effect of those actions.",
      "D: 给定记录动作，相邻观测之间的潜空间速度预测误差。\nW: 衡量世界模型对已执行动作所产生变化的预测精度。",
    ],
    policy_transition: [
      "D: Latent velocity error over the instructed policy's prediction horizon.\nW: Tracks how closely the policy predicts the demonstrated state change.",
      "D: 指令条件下，策略预测时域内的潜空间速度误差。\nW: 衡量策略对示范状态变化的预测精度。",
    ],
    motion_alignment: [
      "D: Mean squared error between the projected latent displacement and the encoded image difference.\nW: Measures agreement between latent motion and observed visual change.",
      "D: 潜空间位移经投影后与图像差分特征之间的均方误差。\nW: 衡量潜空间运动与可见画面变化的一致性。",
    ],
    state_visreg: [
      "D: Distribution regularization on visual state embeddings.\nW: Tracks how far sampled state features depart from the target distribution.",
      "D: 视觉状态特征的分布正则项。\nW: 衡量采样状态特征偏离目标分布的程度。",
    ],
    difference_visreg: [
      "D: Distribution regularization on visual difference embeddings.\nW: Tracks the distribution of features encoding motion between frames.",
      "D: 图像差分特征的分布正则项。\nW: 衡量帧间运动特征偏离目标分布的程度。",
    ],
  },
  just_action: {
    loss_action: weightedAction,
    loss_foresight: [
      "D: Weighted cosine distance between projected features and future video-latent targets.\nW: Tracks future visual prediction across the configured frame offsets.",
      "D: 投影特征与未来视频潜特征之间的加权余弦距离。\nW: 衡量模型在指定时间偏移上的视觉预测精度。",
    ],
  },
  evo1: { loss_flow: validFlow },
  gr00t_n17: { loss_flow: validFlow },
  hyvla05: { loss_flow: perSampleFlow },
  spirit: { loss_flow: validFlow },
  vla_jepa: { loss_action: perSampleFlow },
  fastwam: { loss_video: weightedVideo, loss_action: weightedAction },
  g05: {
    loss_flow: [
      "D: Coordinate-weighted CFM velocity MSE over continuous demonstration actions.\nW: Measures continuous action-head fit under per-dimension importance weights.",
      "D: 按动作维度权重加权平均的连续动作流速度均方误差。\nW: 衡量给定维度重要性权重下的连续动作流场拟合精度。",
    ],
  },
  lingbot_va: {
    latent_loss: timestepWeightedVideo,
    loss_action: timestepWeightedAction,
  },
  longwam: {
    loss_video: [
      "D: Unweighted, noise-timestep-weighted CFM velocity error on valid future video features.\nW: Tracks future visual-feature prediction quality prior to applying $\\lambda_{\\mathrm{video}}$.",
      "D: 有效未来视频特征上按噪声时间步加权的流速度误差（未乘视频分支权重）。\nW: 在排除 $\\lambda_{\\mathrm{video}}$ 缩放干扰下评估未来画面特征预测是否改善。",
    ],
    loss_action: [
      "D: Unweighted, noise-timestep-weighted CFM velocity error over valid action steps.\nW: Tracks raw action denoising accuracy prior to applying $\\lambda_{\\mathrm{action}}$.",
      "D: 有效动作时间步上按噪声时间步加权的流速度误差（未乘动作分支权重）。\nW: 在排除 $\\lambda_{\\mathrm{action}}$ 缩放干扰下评估动作去噪精度。",
    ],
  },
  openvla: { action_ce: openvlaActionCE },
  openwam: { loss_video: weightedVideo, loss_action: weightedAction },
  pi0: { loss_flow: piFlow },
  pi05: { loss_flow: piFlow },
  smolvla: { loss_flow: smolFlow },
  wall_oss_05: { loss_flow: wallFlow },
  xiaomi_robotics1: { loss_l1: xiaomiL1 },
};

const aliases = {
  flow_loss: "loss_flow", fm_loss: "loss_flow", loss_flow_matching: "loss_flow",
  diffusion_loss: "loss_diffusion", fast_loss: "loss_fast", vlm_loss: "loss_vlm", text_loss: "loss_text",
  action_loss: "loss_action", video_loss: "loss_video", kld_loss: "loss_kl",
  prior_reconstruction_weighted: "loss_prior_reconstruction_weighted",
  kld_loss_weighted: "loss_kl_weighted", l1_loss: "loss_l1",
  classification_loss: "loss_classification", classification_loss_weighted: "loss_classification_weighted",
  recon_l1_error: "loss_vq_reconstruction", vq_loss: "loss_vq_commitment",
  primary_code_loss: "loss_primary_code", secondary_code_loss: "loss_secondary_code", offset_loss: "loss_offset",
  action_error_max: "mean_batch_max_action_error", n_different_codes: "mean_batch_distinct_codes",
  n_different_combinations: "mean_batch_distinct_combinations",
};

export function selectablePhases(run) {
  const aliases = run.objective_aliases || [];
  if (!aliases.length) return run.phases;
  return Object.fromEntries(Object.entries(run.phases).map(([name, phase]) => [
    name,
    {
      ...phase,
      metrics: phase.metrics.filter((key) => !aliases.includes(key)),
      policy_metrics: phase.policy_metrics.filter((key) => !aliases.includes(key)),
    },
  ]));
}

export function canonicalMetric(key, run) {
  if (key === "classification_loss" && run?.policy === "vqbet") return "loss_code_classification";
  if (key === "objective_loss" && run?.policy === "multi_task_dit") {
    const name = run.schema?.components?.[0]?.name;
    const objective = run.config?.model?.objective;
    key = name || (objective ? "loss_" + objective : "loss_objective");
  }
  if (key.startsWith("l1_loss_")) return "loss_l1_" + key.slice(8);
  if (key.startsWith("classification_loss_dim_")) return "loss_classification_dim_" + key.slice("classification_loss_dim_".length);
  return Object.hasOwn(aliases, key) ? aliases[key] : key;
}

export function policyHelp(key, run) {
  const policy = run?.policy;
  const model = run?.config?.model || {};
  const metric = canonicalMetric(key, run);
  if (policy === "smolvla" && metric === "policy/loss") return [
    "D: Raw scalar loss returned directly by the policy forward pass in legacy logs.\nW: Kept for backward log inspection; use Action flow matching loss for the trainer's canonical step aggregate.",
    "D: 旧版日志中由策略前向过程直接返回的原始标量损失。\nW: 供历史日志溯源对照；同一步的训练器规范汇总值请查看动作流匹配损失。",
  ];
  if (metric === "loss" || metric === "policy/loss" || metric === "loss_objective") {
    if (policy === "openwam" && Number.isFinite(model.lambda_video) && Number.isFinite(model.lambda_action))
      return [
        twoModalities[0] + `\nN: Configured weights: $\\lambda_{\\mathrm{video}} = ${model.lambda_video},\\ \\lambda_{\\mathrm{action}} = ${model.lambda_action}$.`,
        twoModalities[1] + `\nN: 本次配置权重：$\\lambda_{\\mathrm{video}} = ${model.lambda_video},\\ \\lambda_{\\mathrm{action}} = ${model.lambda_action}$。`,
      ];
    if (policy === "xiaomi_robotics1" && Number.isFinite(model.freq_coefficient))
      return [
        objectives[policy][0] + `\nN: Configured frequency weight: $\\lambda_{\\mathrm{freq}} = ${model.freq_coefficient}$.`,
        objectives[policy][1] + `\nN: 本次配置频域权重：$\\lambda_{\\mathrm{freq}} = ${model.freq_coefficient}$。`,
      ];
    if (!Object.hasOwn(objectives, policy)) return;
    if (policy === "pi05") {
      if (model.training_recipe === "flow") return piFlowObjective;
      if (model.training_recipe === "ki") return piKi;
    }
    if (policy === "multi_task_dit" && ["diffusion", "flow_matching"].includes(model.objective))
      return model.objective === "diffusion" ? diffusion : flow;
    return objectives[policy];
  }
  if (metric.startsWith("classification_dim_")) {
    if (metric.endsWith("_macro_recall")) return [
      "D: Unweighted arithmetic mean of per-class recalls across all classes with positive support.\nW: Exposes minority-class failure because rare and frequent discrete actions carry equal weight.",
      "D: 对所有存在真实样本的类别分别求召回率后的等权算术平均（Macro-Recall）。\nW: 稀有类别与高频类别权重相等，用于及时暴露少数类漏判。",
    ];
    if (metric.endsWith("_recall")) return [
      "D: Class-specific recall $\\frac{\\mathrm{TP}_c}{\\mathrm{TP}_c + \\mathrm{FN}_c}$ over valid time steps.\nW: Quantifies miss rate for this discrete action class; pair with support to judge statistical reliability.",
      "D: 有效时间步上该离散类别的召回率 $\\frac{\\mathrm{TP}_c}{\\mathrm{TP}_c + \\mathrm{FN}_c}$。\nW: 量化该类别的漏判风险；需结合样本数（support）评估统计可靠性。",
    ];
    if (metric.endsWith("_support")) return [
      "D: Count of valid ground-truth targets belonging to this class ($\\mathrm{TP}_c + \\mathrm{FN}_c$).\nW: Provides the denominator behind class recall so low-support fluctuations are not over-interpreted.",
      "D: 真实标签属于该类别的有效样本总数（$\\mathrm{TP}_c + \\mathrm{FN}_c$）。\nW: 作为对应类别召回率的分母，避免对极少样本引起的波动过度解读。",
    ];
  }
  if (metric.startsWith("classification_confusion_dim_")) return [
    "D: Confusion-matrix cell count of valid actions with the specified $(\\text{true}, \\text{predicted})$ label pair.\nW: Off-diagonal counts pinpoint systematic class confusions between discrete action states.",
    "D: 混淆矩阵中指定（真实类别，预测类别）组合的有效动作计数。\nW: 非对角线高计数直接定位离散动作状态间的系统性混淆模式。",
  ];
  if (metric.startsWith("loss_l1_")) return [
    "D: Unweighted $L_1$ action reconstruction error over this action group's learned continuous dimensions.\nW: Decomposes residual error across subsystems (e.g., arm vs. base/gripper) to pinpoint under-fitted degrees of freedom.",
    "D: 该动作分组内参与训练的连续维度的未加权 $L_1$ 重建误差。\nW: 将总误差拆解至各子系统（如机械臂／夹爪／底盘），定位尚未收敛的自由度。",
  ];
  if (metric.startsWith("loss_classification_dim_")) return [
    "D: Per-dimension discrete cross-entropy $-\\log p_\\theta(y_d \\mid o)$ over valid time steps.\nW: Isolates classification fit of an individual discrete action channel.",
    "D: 有效时间步上该单一离散动作维度的分类交叉熵 $-\\log p_\\theta(y_d \\mid o)$。\nW: 独立诊断单个离散动作通道的分类拟合质量。",
  ];
  const specific = overrides[policy];
  if (specific && Object.hasOwn(specific, metric)) return specific[metric];
  return Object.hasOwn(shared, metric) ? shared[metric] : undefined;
}
