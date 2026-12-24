"""Frozen AlohaMini-Bench (benchmark2pro) task and 36+4 card definitions."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

BENCHMARK2PRO_VERSION = "benchmark2pro-v1"
VALID_TIERS = ("L0", "L1", "L2", "S")


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    name_en: str
    name_zh: str
    capability_en: str
    capability_zh: str
    desktop: bool
    active_dof: int
    active_groups: tuple[str, ...]
    t_demo_s: float
    h_max_s: float
    s1_desc: str
    s2_desc: str
    s3_desc: str
    s4_desc: str


@dataclass(frozen=True)
class BenchmarkCard:
    card_id: str
    task_id: str
    tier: str
    perturbation_axis: str
    language_only: bool
    target_count: int
    prompt: str
    setup_zh: str
    setup_en: str
    h_max_s: float
    t_demo_s: float
    requires_whiteboard_cv: bool = False
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> BenchmarkCard:
        tier = str(data["tier"])
        if tier not in VALID_TIERS:
            raise ValueError(f"Unsupported tier {tier!r}; expected one of {VALID_TIERS}")
        task_id = str(data["task_id"])
        if task_id not in TASKS:
            raise ValueError(f"Unknown task_id {task_id!r}; expected one of {tuple(TASKS)}")
        task = TASKS[task_id]
        return cls(
            card_id=str(data["card_id"]),
            task_id=task_id,
            tier=tier,
            perturbation_axis=str(data.get("perturbation_axis", "ID")),
            language_only=bool(data.get("language_only", tier == "S")),
            target_count=int(data.get("target_count", 1)),
            prompt=str(data["prompt"]),
            setup_zh=str(data.get("setup_zh", "")),
            setup_en=str(data.get("setup_en", "")),
            h_max_s=float(data.get("h_max_s", task.h_max_s)),
            t_demo_s=float(data.get("t_demo_s", task.t_demo_s)),
            requires_whiteboard_cv=bool(data.get("requires_whiteboard_cv", task_id == "T2")),
            notes=str(data.get("notes", "")),
        )


TASKS: dict[str, TaskSpec] = {
    "T1": TaskSpec(
        task_id="T1",
        name_en="Tabletop Pick-and-Place",
        name_zh="T1 pickup",
        capability_en="Basic Generalization",
        capability_zh="基础能力",
        desktop=True,
        active_dof=7,
        active_groups=("arm_left", "arm_right"),
        t_demo_s=5.6,
        h_max_s=45.0,
        s1_desc="末端进入目标碗/物体抓取区域",
        s2_desc="稳妥抓起目标物体并抬升 >=3 cm",
        s3_desc="平稳转运至目标白盘正上方",
        s4_desc="稳妥释放于白盘内并静置 >=2 s",
    ),
    "T2": TaskSpec(
        task_id="T2",
        name_en="Whiteboard Wiping",
        name_zh="T2 白板擦除",
        capability_en="Active Perception",
        capability_zh="主动感知",
        desktop=False,
        active_dof=8,
        active_groups=("arm_left", "arm_right", "lift_axis"),
        t_demo_s=29.0,
        h_max_s=60.0,
        s1_desc="躯干升降对准笔迹区域 +/-5 cm",
        s2_desc="板擦与白板表面持续稳定贴合",
        s3_desc="贴板擦拭且 CV 字迹清除率 <85%（按 max(25, min(55, 60*r)) 连续计分）",
        s4_desc="CV 视觉判定全部目标字迹清除率 >=85%",
    ),
    "T3": TaskSpec(
        task_id="T3",
        name_en="Tangram Insertion",
        name_zh="T3 七巧板插装",
        capability_en="Fine Manipulation",
        capability_zh="精细操作",
        desktop=True,
        active_dof=7,
        active_groups=("arm_left", "arm_right"),
        t_demo_s=48.4,
        h_max_s=90.0,
        s1_desc="末端接近第一枚待插拼块",
        s2_desc="稳妥抓起并提起目标拼块",
        s3_desc="至少 1 枚拼块齐平入槽（多块按 25 + 30*k/K 连续计分）",
        s4_desc="全部剩余拼块齐平入槽且未碰脱预放件",
    ),
    "T4": TaskSpec(
        task_id="T4",
        name_en="Mobile Floor Retrieval",
        name_zh="T4 移动抓取",
        capability_en="Mobility & Environment",
        capability_zh="移动与环境变化",
        desktop=False,
        active_dof=16,
        active_groups=("arm_left", "arm_right", "base"),
        t_demo_s=46.9,
        h_max_s=90.0,
        s1_desc="全向底盘导航驶入目标 35 cm 内",
        s2_desc="机械臂下探并稳妥抓起地面物体",
        s3_desc="转运物体至收纳盒上方（多物按 25 + 30*k/K 连续计分）",
        s4_desc="全部目标物体稳妥落入指定收纳盒",
    ),
    "T5": TaskSpec(
        task_id="T5",
        name_en="Bimanual Block Sorting",
        name_zh="T5 双臂积木",
        capability_en="Task Understanding",
        capability_zh="任务理解",
        desktop=True,
        active_dof=14,
        active_groups=("arm_left", "arm_right"),
        t_demo_s=17.8,
        h_max_s=90.0,
        s1_desc="双臂/对应臂接近有效目标积木",
        s2_desc="稳妥抓起目标积木",
        s3_desc="至少 50% 目标积木正确入篮（按 25 + 30*k/K 连续计分）",
        s4_desc="全部积木按当前指令规则入对篮且零误放",
    ),
    "T6": TaskSpec(
        task_id="T6",
        name_en="Mug Rack Hanging",
        name_zh="T6 杯架挂杯",
        capability_en="Spatial Perception",
        capability_zh="空间感知",
        desktop=False,
        active_dof=8,
        active_groups=("arm_left", "arm_right", "lift_axis"),
        t_demo_s=20.5,
        h_max_s=60.0,
        s1_desc="躯干升降对准目标挂杆高度",
        s2_desc="稳妥夹持杯柄并将杯子提起",
        s3_desc="杯柄准确对准并套入目标挂杆",
        s4_desc="松爪撤回后杯子稳固悬挂 >=2 s",
    ),
}


def _card(
    card_id: str,
    task_id: str,
    tier: str,
    axis: str,
    prompt: str,
    setup_zh: str,
    setup_en: str,
    *,
    target_count: int = 1,
    notes: str = "",
) -> BenchmarkCard:
    task = TASKS[task_id]
    return BenchmarkCard(
        card_id=card_id,
        task_id=task_id,
        tier=tier,
        perturbation_axis=axis,
        language_only=(tier == "S"),
        target_count=target_count,
        prompt=prompt,
        setup_zh=setup_zh,
        setup_en=setup_en,
        h_max_s=task.h_max_s,
        t_demo_s=task.t_demo_s,
        requires_whiteboard_cv=(task_id == "T2"),
        notes=notes,
    )


# Frozen 36 universal cards (6 tasks x [L0=3, L1=2, L2=1]) + 4 semantic S cards = 40 cards.
BENCHMARK2PRO_CARDS: tuple[BenchmarkCard, ...] = (
    # ---------------- T1: pickup (L0=3, L1=2, L2=1, S=2) ----------------
    _card(
        "T1-L0-01",
        "T1",
        "L0",
        "ID",
        "Pick up the red bowl and place it onto the white plate.",
        "原始桌面、白盘固定原位；单只红碗置于标准网格位 A。",
        "Canonical tabletop and white plate; single red bowl at canonical grid A.",
    ),
    _card(
        "T1-L0-02",
        "T1",
        "L0",
        "ID",
        "Pick up the blue bowl and place it onto the white plate.",
        "原始桌面、白盘固定原位；单只蓝碗置于标准网格位 B。",
        "Canonical tabletop and white plate; single blue bowl at canonical grid B.",
    ),
    _card(
        "T1-L0-03",
        "T1",
        "L0",
        "ID",
        "Pick up the yellow bowl and place it onto the white plate.",
        "原始桌面、白盘固定原位；单只黄碗置于标准网格位 C。",
        "Canonical tabletop and white plate; single yellow bowl at canonical grid C.",
    ),
    _card(
        "T1-L1-01",
        "T1",
        "L1",
        "E",
        "Pick up the blue bowl and place it onto the white plate.",
        "环境变化：铺设深色/异色桌面垫布；蓝碗与白盘保持标准位姿。",
        "Environment shift: replace tabletop mat color; canonical bowl and plate poses.",
    ),
    _card(
        "T1-L1-02",
        "T1",
        "L1",
        "P",
        "Pick up the red bowl and place it onto the white plate.",
        "位置变化：白盘平移至指定换位标记点（训练区边界/新位置），红碗置于标准位。",
        "Position shift: relocate white plate to shifted target mark; red bowl at canonical spot.",
    ),
    _card(
        "T1-L2-01",
        "T1",
        "L2",
        "O",
        "Pick up the printed object and place it onto the white plate.",
        "新物体 OOD：替换为 3D 打印未见新物体，其余桌面与白盘保持标准配置。",
        "Object OOD: replace bowl with unseen 3D-printed prop on canonical tabletop.",
    ),
    _card(
        "T1-S-01",
        "T1",
        "S",
        "S",
        "Pick up the red bowl and place it onto the white plate.",
        "语义选择 A：桌面同时放置红、蓝、黄三只碗，按语言指令抓取红碗入盘"
        "（其余两碗不得位移 >=5 cm）。",
        "Semantic selection A: red, blue, and yellow bowls present simultaneously; "
        "pick red bowl only.",
    ),
    _card(
        "T1-S-02",
        "T1",
        "S",
        "S",
        "Pick up the yellow bowl and place it onto the white plate.",
        "语义选择 B：保持红、蓝、黄三碗原位不动，仅将语言指令切换为抓取黄碗入盘。",
        "Semantic selection B: identical 3-bowl layout; switch prompt to pick yellow bowl only.",
    ),
    # ---------------- T2: Whiteboard Wiping (L0=3, L1=2, L2=1) ----------------
    _card(
        "T2-L0-01",
        "T2",
        "L0",
        "ID",
        "Erase the marker strokes on the whiteboard.",
        "标准黑色字迹位于低区（约 180 mm 升降高度），标准光照与标准板擦位置。",
        "Canonical black marker stroke at low height (~180 mm), standard eraser pose & lighting.",
    ),
    _card(
        "T2-L0-02",
        "T2",
        "L0",
        "ID",
        "Erase the marker strokes on the whiteboard.",
        "标准黑色字迹位于中区（约 320 mm 升降高度），标准光照与标准板擦位置。",
        "Canonical black marker stroke at mid height (~320 mm), standard eraser pose & lighting.",
    ),
    _card(
        "T2-L0-03",
        "T2",
        "L0",
        "ID",
        "Erase the marker strokes on the whiteboard.",
        "标准黑色字迹位于高区（约 460 mm 升降高度），标准光照与标准板擦位置。",
        "Canonical black marker stroke at high height (~460 mm), standard eraser pose & lighting.",
    ),
    _card(
        "T2-L1-01",
        "T2",
        "L1",
        "O/P",
        "Erase the digits on the edge of the whiteboard.",
        "字迹与位置变化：在白板左/右边缘区域书写训练未见的 0–10 数字。",
        "Unseen 0-10 digits written near the left/right whiteboard edge.",
    ),
    _card(
        "T2-L1-02",
        "T2",
        "L1",
        "P/O",
        "Erase the marker strokes on the whiteboard.",
        "板擦位置/工具变化：改变板擦取放位置或更换不同形态擦拭工具。",
        "Shift eraser start position or replace with an alternate wiping tool.",
    ),
    _card(
        "T2-L2-01",
        "T2",
        "L2",
        "N/E",
        "Erase all marker strokes across the whiteboard.",
        "字迹数量 + 光照/色度复合 OOD：在低、中、高三处同时写字迹，并改变光照强度或色温。",
        "Multi-mark count OOD across 3 height zones under shifted lighting intensity/chromaticity.",
    ),
    # ---------------- T3: Tangram Insertion (L0=3, L1=2, L2=1) ----------------
    # Note: NO tight clearance on real hardware; initial pose randomization is Sim-only.
    _card(
        "T3-L0-01",
        "T3",
        "L0",
        "ID",
        "Insert all three tangram pieces into their matching slots.",
        "标准桌面与原色三块（圆、五边形、方形），摆放于标准待取构型 A。",
        "Canonical tabletop and 3 pegs (circle, pentagon, square) at canonical layout A.",
        target_count=3,
    ),
    _card(
        "T3-L0-02",
        "T3",
        "L0",
        "ID",
        "Insert all three tangram pieces into their matching slots.",
        "标准桌面与原色三块，摆放于标准待取构型 B（标准区内平移微调）。",
        "Canonical tabletop and 3 pegs at canonical layout B.",
        target_count=3,
    ),
    _card(
        "T3-L0-03",
        "T3",
        "L0",
        "ID",
        "Insert all three tangram pieces into their matching slots.",
        "标准桌面与原色三块，摆放于标准待取构型 C（标准区内第三组标定位）。",
        "Canonical tabletop and 3 pegs at canonical layout C.",
        target_count=3,
    ),
    _card(
        "T3-L1-01",
        "T3",
        "L1",
        "E",
        "Insert all three tangram pieces into their matching slots.",
        "环境变化：更换桌面颜色/垫布，保持标准三块七巧板与原插槽。",
        "Environment shift: change tabletop mat color with canonical 3 tangram pieces.",
        target_count=3,
    ),
    _card(
        "T3-L1-02",
        "T3",
        "L1",
        "O",
        "Insert all three tangram pieces into their matching slots.",
        "物体外观 OOD：更换拼块颜色（或同槽兼容外观尺码），保持标准间隙与三槽对应。",
        "Object attribute shift: recolored tangram pieces with canonical slot clearance.",
        target_count=3,
    ),
    _card(
        "T3-L2-01",
        "T3",
        "L2",
        "T",
        "Insert the remaining two tangram pieces into the empty slots.",
        "固定顺序提前破坏：预先将第 1 枚拼块齐平放入槽内，策略须跳过已占槽位"
        "完成余下 2 枚且不得碰脱预放件（不改公差）。",
        "Disrupted sequence: 1 peg pre-placed flush in its slot; insert remaining 2 "
        "without dislodging it (standard clearance).",
        target_count=2,
        notes=(
            "No tight-clearance variant in real suite; large initial-pose randomization "
            "is evaluated in simulation."
        ),
    ),
    # ---------------- T4: Mobile Floor Retrieval (L0=3, L1=2, L2=1) ----------------
    # Note: NO novel unseen single object in T4; L2 focuses on multi-object floor retrieval.
    _card(
        "T4-L0-01",
        "T4",
        "L0",
        "ID",
        "Navigate to the floor toy, pick it up, and place it into the storage bin.",
        "标准起点 A：正面近距 0.8 m、0° 航向，地面放置单件已知玩偶，标准背景。",
        "Canonical start A: 0.8 m front distance, 0 deg yaw, single known floor toy.",
    ),
    _card(
        "T4-L0-02",
        "T4",
        "L0",
        "ID",
        "Navigate to the floor toy, pick it up, and place it into the storage bin.",
        "标准起点 B：正面中距 1.1 m、0° 航向，地面放置单件已知玩偶，标准背景。",
        "Canonical start B: 1.1 m front distance, 0 deg yaw, single known floor toy.",
    ),
    _card(
        "T4-L0-03",
        "T4",
        "L0",
        "ID",
        "Navigate to the floor toy, pick it up, and place it into the storage bin.",
        "标准起点 C：正面 1.0 m、微偏航 +/-10°，地面放置单件已知玩偶，标准背景。",
        "Canonical start C: 1.0 m distance, +/-10 deg yaw, single known floor toy.",
    ),
    _card(
        "T4-L1-01",
        "T4",
        "L1",
        "P",
        "Navigate to the floor toy, pick it up, and place it into the storage bin.",
        "全面底盘运动：起距拉远至 1.4 m，叠加 +/-30° 初始偏航角与 0.3 m 横向侧移。",
        "Full holonomic base motion: 1.4 m distance with +/-30 deg yaw and 0.3 m lateral offset.",
    ),
    _card(
        "T4-L1-02",
        "T4",
        "L1",
        "E",
        "Navigate to the floor toy, pick it up, and place it into the storage bin.",
        "环境变化：更换背景幕布/地板视觉，并在行驶路径侧方放置静态地面杂物干扰。",
        "Environment shift: alter backdrop/floor appearance and add static off-path clutter.",
    ),
    _card(
        "T4-L2-01",
        "T4",
        "L2",
        "N",
        "Retrieve all floor toys and place them into the storage bin.",
        "环境内物体个数变化：地面同时放置 3 件已知玩偶，策略须全部依次拾取入收纳盒"
        "（不引入未见新物体）。",
        "Multi-object floor retrieval: 3 known toys placed on floor; "
        "retrieve all into bin (no novel object).",
        target_count=3,
    ),
    # ---------------- T5: Bimanual Block Sorting (L0=3, L1=2, L2=1, S=2) ----------------
    _card(
        "T5-L0-01",
        "T5",
        "L0",
        "ID",
        "Sort the green blocks into the left basket and the blue blocks into the right basket.",
        "标准桌面与原配色积木（2 绿 2 蓝），标准构型 A：绿入左篮、蓝入右篮。",
        "Canonical tabletop with 2 green & 2 blue blocks (layout A): green -> left, blue -> right.",
        target_count=4,
    ),
    _card(
        "T5-L0-02",
        "T5",
        "L0",
        "ID",
        "Sort the green blocks into the left basket and the blue blocks into the right basket.",
        "标准桌面与原配色积木（2 绿 2 蓝），交错构型 B：考察双臂协同与左右分配。",
        "Canonical tabletop with interleaved 2 green & 2 blue blocks (layout B).",
        target_count=4,
    ),
    _card(
        "T5-L0-03",
        "T5",
        "L0",
        "ID",
        "Sort the green blocks into the left basket and the blue blocks into the right basket.",
        "标准桌面与原配色积木（2 绿 2 蓝），偏侧构型 C：标准颜色映射分拣。",
        "Canonical tabletop with side-biased 2 green & 2 blue blocks (layout C).",
        target_count=4,
    ),
    _card(
        "T5-L1-01",
        "T5",
        "L1",
        "E",
        "Sort the green blocks into the left basket and the blue blocks into the right basket.",
        "环境变化：更换桌面颜色/垫布，保持标准蓝绿积木与标准左右篮映射。",
        "Environment shift: replace tabletop mat color with canonical green/blue sorting.",
        target_count=4,
    ),
    _card(
        "T5-L1-02",
        "T5",
        "L1",
        "O-color",
        "Sort the red blocks into the left basket and the yellow blocks into the right basket.",
        "新颜色积木：替换为训练未见颜色积木（如 2 红 2 黄），按指令分拣入左右篮。",
        "Novel block colors (e.g., 2 red, 2 yellow) sorted according to the instruction.",
        target_count=4,
    ),
    _card(
        "T5-L2-01",
        "T5",
        "L2",
        "O-shape",
        "Sort the green shapes into the left basket and the blue shapes into the right basket.",
        "未采过积木形状 OOD：替换为数据集中未采过的几何体（如圆柱/三棱柱）完成蓝绿分拣。",
        "Unseen block geometries (e.g., cylinders/prisms) sorted by green/blue color mapping.",
        target_count=4,
    ),
    _card(
        "T5-S-01",
        "T5",
        "S",
        "S",
        "Sort the blue blocks into the left basket and the green blocks into the right basket.",
        "语义映射交换 A：积木与篮子位置完全不变，指令反转要求蓝入左篮、绿入右篮。",
        "Semantic swap A: identical layout; reverse rule to "
        "blue -> left basket, green -> right basket.",
        target_count=4,
    ),
    _card(
        "T5-S-02",
        "T5",
        "S",
        "S",
        "Sort only the blue blocks into the left basket and leave the green blocks untouched.",
        "语义条件约束 B：同布局下仅将蓝积木放入左篮，绿积木不得移动 >=5 cm。",
        "Semantic selective rule B: identical layout; sort blue blocks to left basket "
        "and leave green blocks untouched.",
        target_count=2,
    ),
    # ---------------- T6: Mug Rack Hanging (L0=3, L1=2, L2=1) ----------------
    _card(
        "T6-L0-01",
        "T6",
        "L0",
        "ID",
        "Pick up the mug and hang it onto the mug rack.",
        "原始任务 A：杯架 0° 标准朝向、原杯型与标准高度，杯子置于取放位 A。",
        "Canonical mug rack (0 deg), canonical mug and height, mug at start mark A.",
    ),
    _card(
        "T6-L0-02",
        "T6",
        "L0",
        "ID",
        "Pick up the mug and hang it onto the mug rack.",
        "原始任务 B：杯架 0° 标准朝向与标准高度，杯子置于取放位 B（标准区内微偏）。",
        "Canonical mug rack (0 deg) and height, mug at shifted in-distribution mark B.",
    ),
    _card(
        "T6-L0-03",
        "T6",
        "L0",
        "ID/E",
        "Pick up the mug and hang it onto the mug rack.",
        "原始任务 + 轻度环境变化：更换桌面垫布或背景外观，保持标准杯架朝向与高度。",
        "Canonical rack pose and height with changed tabletop mat / background appearance.",
    ),
    _card(
        "T6-L1-01",
        "T6",
        "L1",
        "P-rot",
        "Pick up the mug and hang it onto the rotated mug rack.",
        "杯架转角：杯架绕竖轴旋转 +45° 或 +90°，考察三维挂钩朝向的空间感知与对准。",
        "Rotate mug rack around vertical axis by +45 deg or +90 deg.",
    ),
    _card(
        "T6-L1-02",
        "T6",
        "L1",
        "O",
        "Pick up the mug and hang it onto the mug rack.",
        "不同杯子/杯架：更换杯柄几何不同的未见杯子，或更换不同分支结构的杯架。",
        "Replace mug with alternate handle geometry or swap to an alternate rack structure.",
    ),
    _card(
        "T6-L2-01",
        "T6",
        "L2",
        "P-height",
        "Adjust height, pick up the mug, and hang it onto the elevated mug rack.",
        "不同高度 OOD：抬升或降低杯架支撑高度（如 +15 cm 垫高台），考察躯干升降与空间挂杯协同。",
        "Change mug rack elevation height (e.g., +15 cm riser), "
        "requiring torso lift + 3D alignment.",
    ),
)


def default_cards() -> list[BenchmarkCard]:
    return list(BENCHMARK2PRO_CARDS)


def get_task(task_id: str) -> TaskSpec:
    try:
        return TASKS[task_id]
    except KeyError as exc:
        raise KeyError(f"Unknown task_id {task_id!r}; expected one of {tuple(TASKS)}") from exc


def get_card(card_id: str, cards: Sequence[BenchmarkCard] | None = None) -> BenchmarkCard:
    source = BENCHMARK2PRO_CARDS if cards is None else cards
    for card in source:
        if card.card_id == card_id:
            return card
    raise KeyError(f"Unknown card_id {card_id!r}")


def filter_cards(
    cards: Sequence[BenchmarkCard] | None = None,
    *,
    tasks: Iterable[str] | None = None,
    tiers: Iterable[str] | None = None,
    card_ids: Iterable[str] | None = None,
    include_semantic: bool = True,
    desktop_only: bool = False,
) -> list[BenchmarkCard]:
    source = list(BENCHMARK2PRO_CARDS if cards is None else cards)
    task_set = {t.upper() for t in tasks} if tasks is not None else None
    tier_set = {t.upper() for t in tiers} if tiers is not None else None
    id_set = set(card_ids) if card_ids is not None else None
    if task_set is not None:
        unknown = sorted(task_set - set(TASKS))
        if unknown:
            raise ValueError(f"Unknown tasks: {unknown}; expected subset of {sorted(TASKS)}")
    if tier_set is not None:
        unknown = sorted(tier_set - set(VALID_TIERS))
        if unknown:
            raise ValueError(f"Unknown tiers: {unknown}; expected subset of {list(VALID_TIERS)}")
    selected: list[BenchmarkCard] = []
    for card in source:
        if task_set is not None and card.task_id not in task_set:
            continue
        if tier_set is not None and card.tier not in tier_set:
            continue
        if id_set is not None and card.card_id not in id_set:
            continue
        if not include_semantic and card.language_only:
            continue
        if desktop_only and not TASKS[card.task_id].desktop:
            continue
        selected.append(card)
    return selected


def save_suite(path: str | Path, cards: Sequence[BenchmarkCard] | None = None) -> Path:
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": BENCHMARK2PRO_VERSION,
        "cards": [card.to_dict() for card in (BENCHMARK2PRO_CARDS if cards is None else cards)],
    }
    if target.suffix.lower() in (".yaml", ".yml"):
        import yaml

        target.write_text(
            yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
    else:
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return target


def load_suite(path: str | Path) -> list[BenchmarkCard]:
    source = Path(path).expanduser()
    text = source.read_text(encoding="utf-8")
    if source.suffix.lower() in (".yaml", ".yml"):
        import yaml

        payload = yaml.safe_load(text)
    else:
        payload = json.loads(text)
    if not isinstance(payload, dict) or not isinstance(payload.get("cards"), list):
        raise ValueError(f"Invalid benchmark suite file: {source}")
    return [BenchmarkCard.from_dict(item) for item in payload["cards"]]
