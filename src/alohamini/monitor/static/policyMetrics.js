// Metric names can be shared across policies even when their training targets differ.
const flow = [
  "At a sampled noise level, the policy predicts the flow velocity that connects noise and a demonstration action. A smaller mean squared error means a closer prediction of that training target.",
  "在随机采样的噪声水平下，模型预测连接噪声与示范动作的流速度。均方误差越小，预测越接近训练使用的目标速度。",
];
const validFlow = [
  "Mean squared difference between predicted and target flow velocities at a sampled noise level. Only valid action values enter the mean. A smaller value means a closer velocity prediction on those actions.",
  "在采样的噪声水平下，计算预测与目标流速度的均方误差，只对有效动作值求平均。数值越小，表示在这些动作上的流速度预测越准确。",
];
const perSampleFlow = [
  "Mean squared error in predicted action flow velocity. Each demonstration is averaged over its valid actions first, so a shorter valid sequence has the same sample weight as a longer one.",
  "比较预测与目标动作流速度的均方误差。先在每个样本的有效动作上求平均，再对样本求平均，因此有效序列较短的样本与较长的样本具有相同的样本权重。",
];
const diffusion = [
  "Mean squared error when denoising an action sequence. The configured target is either the added noise or the original action. At the same setting, a lower value means a closer prediction.",
  "动作序列去噪时的均方误差。根据训练配置，预测目标是加入的噪声或原始动作。在相同配置下，数值越低，预测越接近目标。",
];
const videoFlow = [
  "Mean squared error in the flow velocity predicted for noisy video features. Lower values mean the model more closely predicts how those features change during denoising.",
  "视频特征加噪后，比较预测流速度与目标流速度的均方误差。数值越低，模型对视频特征去噪方向和幅度的预测越准确。",
];
const weightedVideo = [
  "Video denoising error multiplied by the video loss weight. This curve shows how much the video prediction term contributes to the objective in this run.",
  "视频特征的去噪误差乘以视频损失权重。这条曲线显示视频预测在本次训练中计入总损失的数值。",
];
const weightedAction = [
  "Action denoising error multiplied by the action loss weight. This curve shows how much the action prediction term contributes to the objective in this run.",
  "动作序列的去噪误差乘以动作损失权重。这条曲线显示动作预测在本次训练中计入总损失的数值。",
];
const twoModalities = [
  "The objective adds the video and action denoising errors using their configured weights. Compare the two curves to see which prediction accounts for a change in the total.",
  "视频特征和动作序列各有一个去噪目标，总损失是两项误差的加权和。对照两条分项曲线，可以看出总损失的变化主要来自哪一项。",
];
const smolFlow = [
  "Images, instructions and robot state condition the action prediction. The only objective is the mean squared error between predicted flow velocity and noise minus the normalized demonstration action, averaged over valid steps and learned action dimensions.\nA lower loss means more accurate denoising. Per-channel action MAE in Evaluation shows how far the generated actions deviate from the demonstrations.",
  "图像、指令和机器人状态为动作预测提供条件。唯一的训练目标是预测动作的流速度，目标值为噪声减去归一化的示范动作。只在有效时间步和参与训练的动作维度上计算均方误差。\n损失下降表示去噪预测更准确。想看生成动作与示范实际相差多少，可查看评估页的分通道动作 MAE。",
];
const piFlow = [
  "Mean squared error in the predicted action flow velocity, before the flow loss weight. The average includes padded action dimensions and repeated actions at the end of an episode.",
  "预测动作流速度的均方误差，曲线显示乘以流匹配权重前的值。求平均时包含填充的动作维度和回合末尾重复的动作。",
];
const fastTokens = [
  "Cross-entropy for the FAST tokens that encode the demonstration actions. A lower value means the model assigns higher probability to the recorded action tokens.",
  "将示范动作编码为 FAST 词元，计算预测这些词元的交叉熵。数值越低，模型分给示范动作词元的概率越高。",
];
const tokenLanguage = [
  "Cross-entropy for predicting the target text tokens from the vision-language training examples. A lower value means the model assigns higher probability to the target text.",
  "在视觉语言训练样本上，计算预测目标文本词元的交叉熵。数值越低，模型分给目标文本的概率越高。",
];
const wallFlow = [
  "The policy uses its predicted flow velocity to reconstruct the clean action. It measures mean squared error against the demonstration over valid action coordinates. A lower value means a closer reconstruction.",
  "模型用预测的流速度还原动作，在有效动作维度上计算还原值与示范动作的均方误差。数值越低，还原的动作越接近示范。",
];
const splineDiffusion = [
  "The diffusion model denoises the knot and control-point parameters of the action spline. A lower loss means a closer prediction of the configured denoising target in spline parameter space.",
  "扩散模型对描述动作轨迹的 B 样条节点和控制点参数去噪。损失越低，模型在样条参数空间中对去噪目标的预测越准确。",
];
const cdpDiffusion = [
  "Squared denoising error on future actions, divided by the size of the whole trajectory, including its history. Compare runs with the same history and prediction lengths to assess future-action denoising.",
  "只计算未来动作的去噪平方误差，分母包含整段轨迹的历史和未来位置。历史长度与预测长度相同时，可以用它比较未来动作的去噪效果。",
];
const ditDiffusion = [
  "Squared error in the predicted noise on valid action steps. Errors are summed over time and averaged over samples and action dimensions, so longer valid sequences can increase the loss.",
  "预测噪声与实际加入噪声的平方误差。先把有效动作时间步的误差相加，再对样本和动作维度求平均。有效序列越长，累加的误差项越多。",
];
const acditDiffusion = [
  "Mean squared denoising error over the model's full action width, including padded dimensions. The time-step mask determines whether episode-end padding also enters the average.",
  "在模型的全部动作维度上计算去噪均方误差，包括填充的维度。回合末尾的填充时间步是否参与平均，由掩码配置决定。",
];
const xActions = [
  "Mean squared error between the predicted clean action and the demonstration on the robot's recorded action dimensions. Lower values mean closer action reconstruction from a noisy input.",
  "比较模型还原的动作与示范动作，只在数据集记录的机器人动作维度上计算均方误差。数值越低，从加噪输入还原的动作越接近示范。",
];

const shared = {
  loss_flow: flow,
  loss_diffusion: diffusion,
  loss_fast: fastTokens,
  loss_vlm: tokenLanguage,
  loss_l1: [
    "Mean absolute difference between predicted and demonstrated actions over valid action elements. Lower values mean closer action reconstruction in the training representation.",
    "在有效动作上计算预测与示范的平均绝对误差。数值越低，模型在训练所用动作表示下还原示范的误差越小。",
  ],
  loss_kl: [
    "KL divergence from the learned latent posterior to its standard normal prior, before weighting. A smaller value means the posterior is closer to the prior. The action L1 curve shows reconstruction accuracy.",
    "衡量编码器得到的潜变量后验分布与标准正态先验的 KL 散度，显示加权前的数值。值越小，两种分布越接近。动作重建是否准确可以看 L1 损失。",
  ],
  loss_kl_weighted: [
    "KL divergence multiplied by the weight applied at this training step. This is the part of the objective due to latent regularization.",
    "KL 散度乘以当前训练步实际使用的权重，表示潜变量正则项在总损失中的数值。",
  ],
  loss_classification: [
    "Cross-entropy for the discrete action heads over valid targets, before weighting. A lower value means the model gives the demonstrated classes higher probability.",
    "在有效时间步上计算离散动作分类头的交叉熵，显示加权前的数值。值越低，模型分给示范动作类别的概率越高。",
  ],
  loss_classification_weighted: [
    "Discrete action cross-entropy multiplied by its training weight. This is the contribution of discrete action prediction to the objective.",
    "离散动作的交叉熵乘以训练权重，表示预测离散动作这一项在总损失中的数值。",
  ],
  loss_video: videoFlow,
  loss_action: flow,
  loss_video_weighted: weightedVideo,
  loss_action_weighted: weightedAction,
  joints_loss: xActions,
  loss_mse: [
    "Weighted mean squared error between the predicted flow velocity and demonstration action minus noise on valid coordinates. It measures prediction error at individual action time steps.",
    "在有效动作维度和时间步上，计算预测流速度与目标值（示范动作减去噪声）的加权均方误差。它衡量每个时间步上流速度预测的偏差。",
  ],
  loss_freq: [
    "On complete action chunks, the model transforms predicted and target flow velocities along time with a real FFT. It averages the weighted magnitudes of their complex coefficient differences over the included channels and frequencies. A peak that is the right size but occurs at the wrong time also increases this loss.",
    "对完整动作序列，沿时间轴分别对预测流速度和目标流速度做傅里叶变换。在参与计算的动作维度和频率上，对复数系数之差的模取加权平均。数值越低，两者的频率成分越接近。即使幅值相同，峰值出现的时间错开也会产生误差。",
  ],
  loss_score: [
    "Mean squared error between each candidate's predicted score and its measured mean absolute action error. A lower value means the score estimates candidate error more accurately.",
    "比较每个候选动作的预测评分与它相对示范的实际平均绝对误差，计算均方误差。数值越低，评分对候选动作误差的估计越准确。",
  ],
  losses_after_forward: [
    "Flow prediction error averaged over the full action window, including time steps filled past the episode end. Subtract the mean with those errors zeroed to find their contribution to this average.",
    "对整个动作窗口的流速度预测误差求平均，包括回合结束后的填充时间步。减去填充误差置零后的均值，即可得到这些位置对整个窗口均值的贡献。",
  ],
  losses_after_in_ep_bound: [
    "Squared errors at padded time steps are set to zero, then averaged over the full window. More padding can lower this mean even if the error on valid actions stays the same.",
    "将填充时间步的平方误差置零，仍按整个动作窗口求平均。即使有效动作上的误差相同，填充时间步更多的批次也可能得到更低的值。",
  ],
  losses_after_rm_padding: [
    "Mean after trimming the action dimensions. This trainer already selected the learned dimensions before masking time steps, so the value equals the mean with padded errors zeroed.",
    "按动作维度截取后再次计算均值。本训练器在处理时间步前已选好参与训练的动作维度，因此这个值与填充误差置零后的均值相同。",
  ],
  active_action_dims: [
    "Mean number of valid time-step and action-dimension pairs per sample. A change shows that more or fewer action values contributed to the batch loss.",
    "先统计每个样本中有效的时间步与动作维度组合数，再对样本取平均。数值变化表示每个样本参与计算损失的动作值数量发生了变化。",
  ],
  wm_loss: [
    "Mean absolute difference between predicted future visual features and the video encoder's features on valid future observations. A lower value means the model predicts those features more accurately.",
    "比较预测的未来视觉特征与视频编码器从真实未来观测中提取的特征，在有效位置上计算平均绝对误差。数值越低，未来视觉特征预测越准确。",
  ],
  prediction_loss: [
    "Mean squared error between the predicted next visual representation and the representation encoded from the next observation, over valid transitions. It measures how well the model anticipates the visual consequences of actions.",
    "利用历史观测和动作预测下一次观测的视觉表示，在有效的相邻观测之间计算与编码器目标的均方误差。它衡量模型预测动作之后视觉变化的能力。",
  ],
  sigreg_loss: [
    "SIGReg measures how far random projections of the visual representations depart from a standard normal distribution. Lower values mean the projected distributions better match that target.",
    "SIGReg 衡量视觉表示在随机方向上的投影分布与标准正态分布的差异。数值越低，投影分布越接近这个正则化目标。",
  ],
  ce_loss: [
    "Loss for predicting supervised action or reasoning tokens. It uses weighted cross-entropy and includes a logit penalty when configured. At fixed settings, lower values indicate better fit to the token objective.",
    "预测有监督的离散动作词元或推理文本词元，使用加权交叉熵。启用相应配置时还会加入对输出分数的正则项。在同一配置下，数值下降表示对该词元目标的拟合改善。",
  ],
  loss_text: [
    "Loss for predicting supervised text tokens, using cross-entropy and the configured logit penalty. It measures the text branch's fit before its objective weight is applied.",
    "对有监督的文本词元计算交叉熵，按配置加入对输出分数的正则项。它衡量文本分支的拟合情况，曲线显示乘以该分支权重前的值。",
  ],
  seq_wise_loss: [
    "Weighted router penalty for uneven use of mixture-of-experts branches within a sequence. Changes show how the distribution of work across experts affects the objective.",
    "衡量同一序列的词元在各专家之间分配是否均衡，曲线已计入路由均衡权重。数值变化反映专家使用情况对总损失的影响。",
  ],
  router_z_loss: [
    "Weighted penalty on the squared log-sum-exp of the router logits. A rise means their aggregate scale is incurring a larger penalty.",
    "对专家路由器输出分数的 log-sum-exp 求平方后加权。数值上升表示这些分数的整体尺度带来了更大的正则化损失。",
  ],
  depth_loss: [
    "Smooth L1 error against the depth teacher's features for the current observation, before the alignment weight. Lower values mean the current scene representation better matches the teacher.",
    "用平滑 L1 损失比较当前观测的预测特征与深度教师模型的特征，显示加权前的值。数值越低，当前场景的表示与教师特征越接近。",
  ],
  future_depth_loss: [
    "Smooth L1 error when predicting the depth teacher's features for a future observation, before weighting. Lower values mean a closer prediction of future scene geometry in the teacher's representation.",
    "用平滑 L1 损失比较预测的未来特征与深度教师模型从未来观测提取的特征，显示加权前的值。数值越低，模型对教师表示中未来场景几何的预测越准确。",
  ],
  future_video_loss: [
    "Difference between predicted future visual features and video teacher features under the configured feature loss. A lower value means closer prediction of the teacher's future representation.",
    "按配置的特征损失比较预测的未来视觉特征与视频教师模型的特征。数值越低，对教师模型未来视觉表示的预测越准确。",
  ],
  current_video_loss: [
    "Difference between predicted features for current image patches and the video teacher's current patch features. A lower value means the current observation is represented more like the teacher's.",
    "比较当前图像各区域的预测特征与视频教师模型对应区域的特征。数值越低，当前画面的局部表示与教师特征越接近。",
  ],
  loss_vq_reconstruction: [
    "Mean absolute error between a demonstration action chunk and its reconstruction from quantized codes. Lower values mean the codebook and decoder retain more action detail.",
    "将示范动作序列编码、量化并解码，计算重建动作与示范的平均绝对误差。数值越低，码本和解码器能保留的动作细节越多。",
  ],
  loss_vq_commitment: [
    "Sum of the quantizer commitment losses across codebook levels, before its factor of five in the objective. A lower value means the encoder representations lie closer to their assigned codes.",
    "将各级码本的量化承诺损失相加，曲线显示乘以总损失中系数 5 之前的值。数值越低，编码器表示与分配给它的码字越接近。",
  ],
  loss_code_classification: [
    "Weighted sum of the two focal losses for predicting the demonstration's code indices. It measures code selection before the continuous offset is applied.",
    "预测示范动作对应的一、二级码字，将两级焦点损失加权相加。它衡量模型选择离散动作码字的能力。",
  ],
  loss_primary_code: [
    "Focal loss for the first codebook level before weighting. A fall means the model fits the demonstration's coarse action codes better.",
    "预测示范动作一级码字的焦点损失，显示加权前的值。数值下降表示对粗略动作编码的拟合改善。",
  ],
  loss_secondary_code: [
    "Focal loss for the second, residual codebook level before weighting. It measures how accurately the policy models the refinement to the first code.",
    "预测二级残差码字的焦点损失，显示加权前的值。它衡量模型对一级编码所需细节修正的拟合情况。",
  ],
  loss_offset: [
    "Mean absolute error between the demonstration and the decoded action after adding the predicted offset, before weighting. Compare with decoded action MAE to see how much the offset corrects.",
    "在解码动作上加上预测偏移量，计算与示范动作的平均绝对误差，显示加权前的值。与修正前的解码动作 MAE 对照，可以看出偏移修正的效果。",
  ],
  equal_primary_code_rate: [
    "Fraction of sampled first-level codes that match the codes assigned to the demonstration. A higher fraction means more coarse code choices match.",
    "采样的一级码字与示范动作所分配码字一致的比例。数值越高，匹配示范的粗略动作编码越多。",
  ],
  equal_secondary_code_rate: [
    "Fraction of sampled second-level codes that match the demonstration's residual codes. A higher fraction means more refinement choices match.",
    "采样的二级码字与示范动作残差码字一致的比例。数值越高，与示范一致的细节编码越多。",
  ],
  mean_batch_distinct_codes: [
    "Number of distinct codes used by the encoder at each codebook level, summed across levels and averaged over microbatches. It shows how widely the batch uses the codebooks.",
    "分别统计编码器在各级码本中用到的不同码字数，求和后对微批次取平均。它反映这些样本用到了多少码字。",
  ],
  mean_batch_distinct_combinations: [
    "Number of different code pairs assigned to action chunks, averaged over microbatches. At the same batch size, it shows how many distinct combinations represent the sampled actions.",
    "统计动作序列使用的不同码字组合数，再对微批次取平均。在批大小相同时，可比较样本中的动作用到了多少种编码组合。",
  ],
  vq_action_error: [
    "Mean absolute difference between the demonstration and actions decoded from sampled codes before adding offsets. It measures the error from code selection and decoding alone.",
    "从采样码字解码动作，在加入偏移量前计算与示范动作的平均绝对误差。它反映选择码字并解码后还剩多少动作误差。",
  ],
  action_mse_error: [
    "Mean squared error between the offset-corrected actions and the demonstrations. Squaring gives large errors more influence than in the corrected action MAE.",
    "计算偏移修正后动作与示范动作的均方误差。相比修正后的动作 MAE，较大的动作偏差对这个值的影响更大。",
  ],
  mean_batch_max_action_error: [
    "Largest absolute error among all corrected action values in each microbatch, averaged over microbatches. It shows the typical size of the worst error in a batch.",
    "在每个微批次中找出修正后动作值的最大绝对误差，再对这些最大值取平均。它反映一个批次内最严重的动作偏差通常有多大。",
  ],
};
shared.offset_action_error = shared.loss_offset;

const xiaomiL1 = [
  "For each sample, take the lowest mean absolute action error among the candidates, then average across samples. A lower value means the best available candidate is closer to the demonstration.",
  "先计算各候选动作与示范的平均绝对误差，每个样本只取误差最小的候选，再对样本求平均。数值越低，说明候选中最接近示范的动作更准确。",
];
const piKi = [
  "The objective combines action flow matching and FAST action-token prediction. When language data are used, training also includes text-token prediction. Each term uses its configured weight.",
  "将动作流匹配和 FAST 动作词元预测加权相加。使用视觉语言训练数据时，再加入加权的文本词元预测损失。",
];
const piFlowObjective = [
  "The objective is the mean squared error in predicted action flow velocity multiplied by its configured weight. The average includes padded action dimensions and repeated episode-end actions.",
  "总损失是动作流速度预测的均方误差乘以配置的权重。求平均时包含填充的动作维度和回合末尾重复的动作。",
];
const piRecipes = [
  "The flow recipe trains action flow velocity prediction. The knowledge insulation recipe also predicts FAST action tokens and can train on vision-language examples. The component curves show the targets logged by this run.",
  "流匹配训练使用动作流速度预测误差。知识隔离训练还预测 FAST 动作词元，并可加入视觉语言训练样本。分项曲线显示本次训练记录的目标。",
];

const objectives = {
  acdit: acditDiffusion,
  act: [
    "Action reconstruction L1. With the variational encoder enabled, training adds weighted KL divergence. Validation reports action reconstruction L1.",
    "用 L1 损失衡量动作重建误差。启用变分编码器时，训练还会加上加权 KL 散度。验证损失衡量动作重建 L1。",
  ],
  am_act: [
    "Continuous action L1, plus weighted classification loss for configured discrete actions. Training with the variational encoder also adds weighted KL divergence. Validation measures the action terms.",
    "连续动作使用 L1 损失，配置了离散动作时再加上加权分类损失。启用变分编码器时，训练还会加入加权 KL 散度。验证损失衡量动作重建和已启用的分类目标。",
  ],
  bspline: splineDiffusion,
  cdp: cdpDiffusion,
  cosmos3_nano: twoModalities,
  cosmos3_edge: twoModalities,
  diffusion,
  dit_policy: ditDiffusion,
  dm05: validFlow,
  eo1: [
    "The objective is the action flow matching error multiplied by the flow loss weight. Its component curve shows the error before that weight is applied.",
    "总损失是动作流匹配误差乘以配置的权重。流匹配分项显示加权前的误差，可用来观察动作流速度的预测效果。",
  ],
  evo1: validFlow,
  fastwam: twoModalities,
  fineart_vla: [
    "Weighted sum of the active training terms for continuous action flow, text tokens and FAST action tokens. Each component curve shows its value before the branch weight.",
    "对启用的连续动作流匹配、文本词元和 FAST 动作词元预测损失加权求和。各分项曲线显示乘以分支权重前的值。",
  ],
  g05: [
    "The objective adds the enabled branches for continuous action flow and autoregressive token prediction. The token branch can supervise discrete actions or reasoning text.",
    "总损失由启用的连续动作流匹配和自回归词元预测组成。词元预测分支可以学习离散动作或推理文本。",
  ],
  gr00t_n17: validFlow,
  hyvla05: perSampleFlow,
  lewm: [
    "Visual prediction error plus weighted SIGReg regularization. The first measures prediction of the next observation after an action, and the second measures the distribution of the learned features.",
    "下一次观测的视觉表示预测误差，加上加权的 SIGReg 正则项。前者衡量动作之后的视觉预测效果，后者衡量学到的特征分布。",
  ],
  lingbot_va: [
    "The objective adds flow matching errors for video features and actions. Both include their noise-timestep weights. Compare the two terms to locate changes in visual or action denoising.",
    "将视频特征和动作的流匹配误差相加，两项都已按各自的噪声时间步加权。分别查看它们，可以判断变化来自视觉预测还是动作预测。",
  ],
  lingbot_vla_v2: [
    "Action flow matching plus router penalties and any enabled depth or video teacher alignment terms. The flow term measures action learning, and the alignment terms measure agreement with teacher features.",
    "总损失包含动作流匹配、专家路由正则项，以及已启用的深度或视频教师特征对齐项。流匹配衡量动作预测，对齐项衡量视觉表示与教师特征的接近程度。",
  ],
  longwam: twoModalities,
  multi_task_dit: [
    "The action objective is either diffusion denoising or flow matching, as selected in the run configuration. Its component curve shows prediction error for that target.",
    "按本次训练配置，对动作执行扩散去噪或流匹配。对应的分项曲线衡量模型对该训练目标的预测误差。",
  ],
  openwam: twoModalities,
  pi0: piFlowObjective,
  pi05: piRecipes,
  pi0_fast: fastTokens,
  smolvla: smolFlow,
  spirit: validFlow,
  vla_jepa: [
    "Action flow matching, with a weighted future visual feature prediction loss when the world model is enabled. The two terms measure action prediction and anticipation of future observations.",
    "使用动作流匹配训练策略。启用世界模型时，加上未来视觉特征预测的加权损失。两项分别衡量动作预测和对未来观测的预测。",
  ],
  vqbet: [
    "During codebook training the objective is reconstruction L1 plus five times the commitment loss. Afterward it adds the weighted code classification and action offset losses. The two stages train different predictions.",
    "训练码本时，总损失是动作重建 L1 加上 5 倍的量化承诺损失。切换到策略训练后，使用加权的码字分类和动作偏移修正损失。两个阶段各有自己的预测目标。",
  ],
  wall_oss_05: wallFlow,
  xiaomi_robotics1: [
    "Half the time-domain flow MSE, plus the frequency loss times its configured coefficient, plus half the best candidate's action L1 and half the score estimation MSE. The first two train flow prediction, the last two train the candidate and scoring heads.",
    "总损失等于 0.5 × 时域流速度均方误差 ＋ 频域权重 × 频域损失 ＋ 0.5 × 最佳候选动作 L1 ＋ 0.5 × 评分均方误差。前两项训练流速度预测，后两项分别训练候选动作和误差评分。",
  ],
  xvla: xActions,
};

const cosmosComponents = {
  loss_video: [
    "Squared flow velocity error on noisy video features. Condition frames contribute zero error and remain in the average. This is the video term before its branch weight.",
    "比较加噪视频特征的预测与目标流速度。作为输入条件的视频帧记为零误差，仍计入均值。曲线显示乘以视频分支权重前的值。",
  ],
  loss_action: [
    "Squared flow velocity error on recorded action dimensions. Condition actions contribute zero error and remain in the average. A lower value means closer action denoising at the same mask and scale.",
    "在数据集中实际记录的动作维度上比较预测与目标流速度。作为输入条件的动作记为零误差，仍计入均值。在相同掩码和尺度下，数值越低，动作去噪预测越准确。",
  ],
};
const overrides = {
  acdit: { loss_diffusion: acditDiffusion },
  am_act: {
    loss_l1: [
      "Absolute reconstruction error on the learned continuous action dimensions. When action groups are configured, their errors are combined using the group weights. It measures continuous action accuracy.",
      "只计算参与训练的连续动作维度的绝对重建误差。配置了动作分组时，按各组权重合并误差。它衡量连续动作的重建精度。",
    ],
  },
  bspline: { loss_diffusion: splineDiffusion },
  cdp: { loss_diffusion: cdpDiffusion },
  cosmos3_nano: cosmosComponents,
  cosmos3_edge: cosmosComponents,
  dit_policy: { loss_diffusion: ditDiffusion },
  dm05: { loss_flow: validFlow },
  evo1: { loss_flow: validFlow },
  gr00t_n17: { loss_flow: validFlow },
  hyvla05: { loss_flow: perSampleFlow },
  spirit: { loss_flow: validFlow },
  vla_jepa: { loss_action: perSampleFlow },
  fastwam: { loss_video: weightedVideo, loss_action: weightedAction },
  g05: { loss_flow: [
    "Squared error in the predicted flow velocity, averaged with the action coordinate weights. A lower value means a better fit to the continuous demonstration actions under these weights.",
    "用动作维度的权重对流速度预测的平方误差取加权平均。数值越低，表示在这些权重下，对连续示范动作的流速度拟合越准确。",
  ] },
  lingbot_va: {
    latent_loss: [
      "Flow prediction error on video features, weighted by noise timestep. Lower values mean the model predicts the video denoising target more accurately at the sampled noise levels.",
      "在视频特征上计算流速度预测误差，按噪声时间步加权。数值越低，对采样噪声水平下视频去噪目标的预测越准确。",
    ],
    loss_action: [
      "Flow prediction error over valid action values, weighted by noise timestep. It measures the action denoising contribution to the joint objective.",
      "在有效动作值上计算流速度预测误差，按噪声时间步加权。它衡量动作去噪在联合训练目标中的误差。",
    ],
  },
  longwam: {
    loss_video: [
      "Flow velocity error on valid future video features, weighted by noise timestep. The curve shows video prediction error before applying the video branch weight.",
      "在有效的未来视频特征上计算流速度预测误差，按噪声时间步加权。曲线显示乘以视频分支权重前的误差，可用来判断未来画面的特征预测是否改善。",
    ],
    loss_action: [
      "Flow velocity error over valid action steps, weighted by noise timestep. The curve shows action denoising error before applying the action branch weight.",
      "在有效动作时间步上计算流速度预测误差，按噪声时间步加权。曲线显示乘以动作分支权重前的误差，可用来判断动作去噪预测是否改善。",
    ],
  },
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
    "Loss reported directly by the policy in older logs. Action flow matching loss shows the trainer's summary for the optimizer step.",
    "旧日志中策略直接返回的损失。同一步的训练器汇总值可在动作流匹配损失中查看。",
  ];
  if (metric === "loss" || metric === "policy/loss" || metric === "loss_objective") {
    if (policy === "openwam" && Number.isFinite(model.lambda_video) && Number.isFinite(model.lambda_action))
      return [
        twoModalities[0] + ` This run uses video weight ${model.lambda_video} and action weight ${model.lambda_action}.`,
        twoModalities[1] + ` 本次视频权重为 ${model.lambda_video}，动作权重为 ${model.lambda_action}。`,
      ];
    if (policy === "xiaomi_robotics1" && Number.isFinite(model.freq_coefficient))
      return [
        objectives[policy][0] + ` This run's frequency coefficient is ${model.freq_coefficient}.`,
        objectives[policy][1] + ` 本次频域权重为 ${model.freq_coefficient}。`,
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
      "Recall averaged equally across classes with observed targets. A frequent class and a rare class each count once.",
      "先分别计算各类别的召回率，再对有真实样本的类别取平均。常见类别和少见类别在均值中的权重相同。",
    ];
    if (metric.endsWith("_recall")) return [
      "Fraction of this class's true action labels that were predicted correctly. A low value means the model frequently misses this class.",
      "在真实标签属于这个类别的动作中，统计被正确识别的比例。数值越低，说明这个类别的动作越容易被漏判。",
    ];
    if (metric.endsWith("_support")) return [
      "Number of valid targets belonging to this class. This is the sample count behind its recall.",
      "真实标签属于这个类别的有效动作数，也是计算该类别召回率的样本数。",
    ];
  }
  if (metric.startsWith("classification_confusion_dim_")) return [
    "Number of valid actions with this true label and predicted label. A large count for two different labels identifies a frequent misclassification.",
    "统计具有这组真实类别和预测类别的有效动作数。两个类别不同时，数值越大，说明这种误判出现得越多。",
  ];
  if (metric.startsWith("loss_l1_")) return [
    "Mean absolute reconstruction error for this group's learned continuous action dimensions before applying its group weight. Compare groups to locate the remaining action error.",
    "在这一组参与训练的连续动作维度上，计算加权前的平均绝对重建误差。对比不同动作组，可以找出误差主要集中在哪一组。",
  ];
  if (metric.startsWith("loss_classification_dim_")) return [
    "Cross-entropy for this discrete action dimension on valid time steps. A lower value means more probability assigned to its demonstrated class.",
    "在有效时间步上计算这个离散动作维度的分类交叉熵。数值越低，模型分给该维度示范类别的概率越高。",
  ];
  const specific = overrides[policy];
  if (specific && Object.hasOwn(specific, metric)) return specific[metric];
  return Object.hasOwn(shared, metric) ? shared[metric] : undefined;
}
