# Copyright (c) 2025 Sun Yansong
# Licensed under the MIT License
# evotoolkit/evo_method/cann_initer/phases/analysis_agent.py
'''
版本: v0.9.6 (规则强制执行 + Plan反思 + 元验收标准)

================================================================================
[v0.9 核心改进]
1. 规则匹配后强制执行：检查 enforcement_level 和 anti_patterns
2. Plan 反思机制：检测"逃避模式"并触发 Plan 修正
3. 元验收标准：验证 Plan 本身是否正确
4. 算子约束库：为复杂算子提供正确方向指引
================================================================================
'''
from ast import IsNot
import json
from operator import is_not
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
from ..parsers import parse_json


# =========================================================================
# [v0.9 新增] 算子约束库 - 指引正确方向，防止"逃避问题"
# =========================================================================
OPERATOR_CONSTRAINTS = {
    "softmax": {
        "category": "reduction",
        "problem_nature": "归约类算子，归约轴(featureDim/totalCols)必须保持数学完整性",
        "correct_approach": [
            "实现三趟遍历分块算法：Phase1(Max) → Phase2(ExpSum) → Phase3(Normalize)",
            "Host 计算 tileCols 和 tilesPerRow，Kernel 必须使用这些参数",
            "Kernel 中必须有 for (tileIdx < tilesPerRow) 的分块循环",
            "UB 分配使用 tileCols 而非 totalCols：pipe.InitBuffer(tileCols * sizeof(float))",
            "维护全局累加器 rowMax 和 rowExpSum",
            # [新增] 对齐约束
            "**所有向量操作（ReduceMax/ReduceSum/Adds/Exp/Muls）的 count 参数必须使用 tileCols**",
            "**DataCopy 的 blockLen 必须是 32 字节（8 个 float）的倍数**",
            "**CopyIn 前必须用 Duplicate 填充整个 buffer（Pass1 用 -1e38f，其他用 0.0f）**",
        ],
        "forbidden_approach": [
            "if (totalCols > X) return GRAPH_FAILED - 这是逃避，不是解决",
            "移除 tileCols/tilesPerRow 参数 - Host-Kernel 必须对齐",
            "直接用 totalCols 分配 UB - 会导致超大输入崩溃",
            "一次加载整行数据 - 无法处理大 featureDim",
            # [新增] 对齐相关禁止项
            "**向量操作使用 validLength 而非 tileCols**",
            "**DataCopy 使用未对齐的 validLength**",
        ],
        "required_tiling_params": ["rowsPerCore", "totalCols", "tileCols", "tilesPerRow"],
        "algorithm_hint": "三趟遍历：(1)分块计算rowMax (2)分块计算expSum (3)分块归一化",
        "acceptance_criteria_hints": [
            "向量操作（ReduceMax、ReduceSum、Adds、Exp、Muls 等）的 count/length 参数是否使用了对齐的固定长度（如 tileCols）而非动态计算的实际有效长度（如 validLength/actualLen）",
            "DataCopy 的长度参数是否能保证 32 字节对齐（8 个 float 的倍数）",
            "在处理最后一个不完整 tile 时，是否使用了 Padding 策略（先填充再计算）而非直接使用动态长度",
            "CopyIn 前是否对 buffer 进行了初始化填充（Max 阶段用极小值如 -1e38f，Sum 阶段用 0.0f）",
            "**[TBuf同步]** 检查所有 TBuf（VECCALC buffer）的 DataCopy 后是否有同步机制，或是否应改用 TQue",
            "**[GM对齐]** 检查 GM 偏移计算，确保每行起始地址是 8 个 float 的倍数",
        ],
    },
    "layernorm": {
        "category": "reduction",
        "problem_nature": "归约类算子，需要计算 mean 和 variance",
        "correct_approach": [
            "分块计算 sum 和 sum_of_squares",
            "维护全局累加器",
            "weight/bias 参数加载必须有同步机制",
        ],
        "forbidden_approach": [
            "添加维度上限检查直接拒绝",
            "TBuf 加载 weight/bias 后不同步直接使用",
            "使用标准库 sqrt() 而非 AscendC 向量化接口",
        ],    
        "required_tiling_params": ["rowsPerCore", "tailRows", "tileLength", "nTiles", "normSize"],
        "acceptance_criteria_hints": [
            "向量操作的 count 参数是否使用对齐的 tileLength 而非动态的 actualTileLen",
            "DataCopy 长度是否 32 字节对齐（8 个 float）",
            "weight/bias 的加载是否有同步？TBuf.Get() + DataCopy 后直接 Mul/Add 是危险模式",
            "ReduceSum 的 workBuffer 是否与 dst 独立？",
            "sqrt() 是否使用了 AscendC 向量化实现而非标准库函数",
        ],
    },
    "reducesum": {
        "category": "reduction",
        "problem_nature": "简单归约，可以直接分块累加",
        "correct_approach": ["分块加载，累加到全局累加器"],
        "forbidden_approach": [],
        "required_tiling_params": ["tileCols", "tilesPerRow"],
        # [v0.9.4 新增]
        "acceptance_criteria_hints": [
            "ReduceSum 的 count 参数是否使用对齐长度而非动态长度",
            "如果使用 TBuf 暂存中间结果，同步机制是否正确",
        ],
    }
}


# =========================================================================
# [v0.9 新增] 元验收标准 - 验证 Plan 本身是否正确
# =========================================================================
META_ACCEPTANCE_CRITERIA = {
    "reduction_operators": {
        "MUST_HAVE": [
            "Kernel 必须能处理任意大小的归约维度（通过分块）",
            "不得通过拒绝大输入来规避 UB 限制",
            "归约操作必须在分块后保持数学正确性",
            "Host 传递的 tile 参数必须被 Kernel 使用"
        ],
        "MUST_NOT": [
            "if (featureDim > X) return FAILED",
            "if (totalCols > X) return FAILED",
            "直接使用全量 featureDim 分配 UB",
            "移除 Host 端的 tile 参数"
        ]
    }
}

# [v0.9 新增] 逃避模式检测关键词
AVOIDANCE_PATTERNS = [
    # if (dim > X) return
    r"if\s*\(\s*featureDim\s*>\s*\d+\s*\)\s*return",  # 精确匹配
    r"if\s*\(\s*totalCols\s*>\s*\d+\s*\)\s*return",
]


class HardCheckVerifier:
    """
    可编程的硬性指标验证器

    设计哲学 (v0.8):
    1. 高置信度才报 FAILED (铁证如山)
    2. 低置信度 → passed=True + hints_for_soft_check
    3. 宁可漏报，不可误报 (False Negative > False Positive)

    hints_for_soft_check 机制:
    - 硬检查不确定的疑点，传递给软检查重点验证
    - 避免简单正则导致的误杀，同时不丢失检查覆盖
    """

    @staticmethod
    def check_ub_size(code: str, max_bytes: int = 196608) -> dict:
        """
        检查 UB 使用量 (仅检测高置信度情况)

        高置信度失败场景:
        - 硬编码数字 AllocTensor(65536) 且可计算超限

        低置信度场景 (放行 + hint):
        - 变量/表达式 AllocTensor(tileLen * bufferNum)
        - 接近阈值但未超 (>80%)
        """
        type_sizes = {
            "float": 4, "half": 2, "int32_t": 4, "int8_t": 1,
            "uint32_t": 4, "uint8_t": 1, "int16_t": 2, "uint16_t": 2,
            "double": 8, "int64_t": 8, "uint64_t": 8
        }

        estimated_usage = 0
        details = []
        hints_for_soft_check = []
        confidence = "high"

        # 策略1: 只匹配硬编码数字的 AllocTensor
        # 匹配: AllocTensor<float>(1024) 或 AllocTensor(1024)
        # 注意: 允许数字前后有空格
        hardcoded_pattern = r'AllocTensor(?:<(\w+)>)?\s*\(\s*(\d+)\s*\)'
        hardcoded_matches = re.findall(hardcoded_pattern, code)

        for dtype, size_str in hardcoded_matches:
            try:
                elem_count = int(size_str)
                dtype = dtype if dtype else "float"  # 默认 float
                byte_size = elem_count * type_sizes.get(dtype, 4)
                estimated_usage += byte_size
                details.append(f"AllocTensor<{dtype}>({elem_count}) = {byte_size} bytes")
            except ValueError:
                continue

        # 策略2: 检测变量/表达式形式 (降低置信度，不报错)
        # 匹配: AllocTensor(variable) 或 AllocTensor(expr * 2) 或 AllocTensor( tileLen )
        variable_pattern = r'AllocTensor(?:<\w+>)?\s*\(\s*[^)]*[a-zA-Z_][a-zA-Z0-9_]*[^)]*\)'
        if re.search(variable_pattern, code):
            confidence = "low"
            hints_for_soft_check.append(
                "UB allocation uses variables/expressions - manually verify total size < 192KB (196608 bytes)"
            )

        # 决策逻辑
        # 高置信度失败: 硬编码数字明确超限
        if estimated_usage > max_bytes and confidence == "high":
            return {
                "passed": False,
                "confidence": "high",
                "estimated_bytes": estimated_usage,
                "max_bytes": max_bytes,
                "details": details + [f"EXCEEDED: {estimated_usage} > {max_bytes} bytes"],
                "hints_for_soft_check": []
            }

        # 接近阈值 (>80%) → 放行但警告
        if estimated_usage > max_bytes * 0.8:
            hints_for_soft_check.append(
                f"UB usage approaching limit: {estimated_usage}/{max_bytes} bytes ({estimated_usage * 100 // max_bytes}%)"
            )

        # 无法检测到任何分配 → 提示软检查
        if not details and not hints_for_soft_check:
            hints_for_soft_check.append(
                "No explicit allocation size detected - verify UB usage in code review"
            )

        return {
            "passed": True,
            "confidence": confidence,
            "estimated_bytes": estimated_usage,
            "max_bytes": max_bytes,
            "details": details if details else ["No hardcoded large allocations detected"],
            "hints_for_soft_check": hints_for_soft_check
        }

    @staticmethod
    def check_queue_pairing(code: str) -> dict:
        """
        检查 AllocTensor/FreeTensor 配对

        高置信度失败:
        - 极端不平衡 (|mismatch| >= 3) 且无条件分支/循环

        低置信度 (放行 + hint):
        - 有 if/else/switch 条件分支 (可能是分支内各自配对)
        - 有 for/while 循环 (可能是 double buffer 模式)
        - 轻微不平衡 (|mismatch| == 1)
        """
        lines = code.split('\n')
        alloc_count = 0
        free_count = 0
        alloc_lines = []
        free_lines = []

        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            # 跳过注释行
            if stripped.startswith('//'):
                continue
            # 移除行内注释
            code_part = line.split('//')[0]

            if 'AllocTensor' in code_part:
                alloc_count += 1
                alloc_lines.append(i)
            if 'FreeTensor' in code_part:
                free_count += 1
                free_lines.append(i)

        mismatch = alloc_count - free_count

        # 检测条件分支和循环
        has_conditional = bool(re.search(
            r'\b(if|else|switch|case)\s*[\(\{]',
            code
        ))
        has_loop = bool(re.search(
            r'\b(for|while)\s*\(',
            code
        ))

        # 检测循环中的分配 (通常是 double buffer 模式)
        has_loop_alloc = bool(re.search(
            r'(for|while)\s*\([^)]*\)\s*\{[^}]*AllocTensor',
            code, re.DOTALL
        ))

        details = []
        if alloc_lines:
            details.append(
                f"AllocTensor: {alloc_count} calls (lines: {alloc_lines[:5]}{'...' if len(alloc_lines) > 5 else ''})")
        if free_lines:
            details.append(
                f"FreeTensor: {free_count} calls (lines: {free_lines[:5]}{'...' if len(free_lines) > 5 else ''})")

        hints_for_soft_check = []

        # ===== 高置信度失败条件 =====
        # 条件: 极端不平衡 (>=2) 且 无条件分支 且 无循环
        if abs(mismatch) >= 3 and not has_conditional and not has_loop:
            return {
                "passed": False,
                "confidence": "high",
                "alloc_count": alloc_count,
                "free_count": free_count,
                "mismatch": mismatch,
                "details": details + [
                    f"SEVERE IMBALANCE: {alloc_count} Alloc vs {free_count} Free, no conditional logic"],
                "hints_for_soft_check": []
            }

        # ===== 低置信度情况 → 全部放行 + hints =====
        if mismatch != 0:
            base_hint = f"Queue count mismatch: {alloc_count} Alloc vs {free_count} Free (diff={mismatch})"

            if has_conditional:
                hints_for_soft_check.append(
                    f"{base_hint}. Conditional branches detected - verify each branch has proper pairing."
                )
            elif has_loop:
                hints_for_soft_check.append(
                    f"{base_hint}. Loop detected - verify if using double-buffer pattern correctly."
                )
            else:
                hints_for_soft_check.append(
                    f"{base_hint}. Please verify allocation/free pairing logic."
                )

            return {
                "passed": True,  # 关键: 放行
                "confidence": "low",
                "alloc_count": alloc_count,
                "free_count": free_count,
                "mismatch": mismatch,
                "details": details,
                "hints_for_soft_check": hints_for_soft_check
            }

        # 完全平衡
        return {
            "passed": True,
            "confidence": "high",
            "alloc_count": alloc_count,
            "free_count": free_count,
            "mismatch": 0,
            "details": details if details else ["No Alloc/Free calls detected"],
            "hints_for_soft_check": []
        }

    @staticmethod
    def check_tiling_param_alignment(tiling_src: str, kernel_src: str) -> dict:
        """
        检查 Tiling 参数使用对齐

        高置信度失败:
        - GET_TILING_DATA 完全缺失 且 kernel 中无任何 tiling 相关引用
        - 定义了 tiling 参数但 0 个被使用

        低置信度 (放行 + hint):
        - 部分成员未使用 (可能是预留字段或条件使用)
        - 无法解析 struct (放行)
        """
        hints_for_soft_check = []

        # 提取 TilingData struct 内容
        struct_patterns = [
            r'struct\s+\w*TilingData\s*\{([^}]+)\}',
            r'struct\s+\w*Tiling\s*\{([^}]+)\}',
            r'BEGIN_TILING_DATA_DEF.*?END_TILING_DATA_DEF',  # CANN 宏定义方式
        ]

        struct_content = None
        for pattern in struct_patterns:
            match = re.search(pattern, tiling_src, re.DOTALL)
            if match:
                struct_content = match.group(1) if match.lastindex else match.group(0)
                break

        # 无法解析 struct → 放行 + hint
        if not struct_content:
            return {
                "passed": True,
                "confidence": "low",
                "tiling_param_count": -1,
                "kernel_usage_count": -1,
                "unused_members": [],
                "details": ["Cannot parse TilingData struct definition"],
                "hints_for_soft_check": ["Verify TilingData struct matches kernel usage manually"]
            }

        # 提取成员名 (支持多种类型)
        member_pattern = r'(?:uint32_t|int32_t|float|half|int64_t|uint64_t|int16_t|uint16_t|int8_t|uint8_t|double|bool)\s+(\w+)\s*;'
        members = re.findall(member_pattern, struct_content)

        # 也匹配 TILING_DATA_FIELD_DEF 宏
        macro_pattern = r'TILING_DATA_FIELD_DEF\s*\(\s*\w+\s*,\s*(\w+)\s*\)'
        members.extend(re.findall(macro_pattern, struct_content))

        tiling_param_count = len(members)

        # ===== 高置信度失败: GET_TILING_DATA 完全缺失 =====
        has_get_tiling = 'GET_TILING_DATA' in kernel_src
        has_tiling_ref = bool(re.search(r'\btiling\w*\b', kernel_src, re.IGNORECASE))

        if not has_get_tiling and not has_tiling_ref and tiling_param_count > 0:
            return {
                "passed": False,
                "confidence": "high",
                "tiling_param_count": tiling_param_count,
                "kernel_usage_count": 0,
                "unused_members": members,
                "details": [
                    "GET_TILING_DATA macro not found in kernel",
                    f"Tiling struct defines {tiling_param_count} params but kernel ignores them"
                ],
                "hints_for_soft_check": []
            }

        # 统计成员使用情况
        used_members = []
        unused_members = []
        for member in members:
            # 检查成员是否在 kernel 中被引用 (排除定义本身)
            if re.search(rf'(?<!struct\s)(?<!\.)\b{member}\b', kernel_src):
                used_members.append(member)
            else:
                unused_members.append(member)

        kernel_usage_count = len(used_members)

        # ===== 高置信度失败: 0 个成员被使用 =====
        if kernel_usage_count == 0 and tiling_param_count > 0:
            return {
                "passed": False,
                "confidence": "high",
                "tiling_param_count": tiling_param_count,
                "kernel_usage_count": 0,
                "unused_members": unused_members,
                "details": [f"CRITICAL: {tiling_param_count} tiling params defined but NONE used in kernel"],
                "hints_for_soft_check": []
            }

        # ===== 低置信度: 部分未使用 → 放行 + hint =====
        if unused_members:
            # 超过一半未使用才警告
            if len(unused_members) > tiling_param_count // 2:
                hints_for_soft_check.append(
                    f"Many tiling members unused ({len(unused_members)}/{tiling_param_count}): {unused_members[:5]}... - verify if intentional"
                )
            else:
                hints_for_soft_check.append(
                    f"Some tiling members unused: {unused_members[:3]} - may be reserved fields"
                )

        details = [
            f"Tiling params defined: {tiling_param_count}",
            f"Used in kernel: {kernel_usage_count}",
        ]
        if used_members:
            details.append(f"Used: {used_members[:5]}{'...' if len(used_members) > 5 else ''}")
        if unused_members:
            details.append(f"Unused: {unused_members[:5]}{'...' if len(unused_members) > 5 else ''}")

        return {
            "passed": True,
            "confidence": "high" if not unused_members else "medium",
            "tiling_param_count": tiling_param_count,
            "kernel_usage_count": kernel_usage_count,
            "unused_members": unused_members,
            "details": details,
            "hints_for_soft_check": hints_for_soft_check
        }

    @staticmethod
    def check_tiling_loop_exists(code: str, op_type: str = "unknown") -> dict:
        """
        检查 Tiling Loop 存在性 (针对复杂算子)

        高置信度失败:
        - Softmax/Reduction/LayerNorm 算子完全无循环结构

        低置信度 (放行 + hint):
        - 有循环但无明显 tiling 关键词
        - 未知算子类型
        """
        hints_for_soft_check = []

        # 检测各类循环
        for_pattern = r'for\s*\([^)]+\)\s*\{'
        while_pattern = r'while\s*\([^)]+\)\s*\{'
        do_while_pattern = r'do\s*\{[^}]+\}\s*while'

        for_loops = re.findall(for_pattern, code)
        while_loops = re.findall(while_pattern, code)
        do_while_loops = re.findall(do_while_pattern, code, re.DOTALL)

        loop_count = len(for_loops) + len(while_loops) + len(do_while_loops)

        # 检测 tiling 相关关键词 (大小写不敏感)
        tiling_keywords = [
            'tileNum', 'tileLength', 'tileSize', 'tileCount',
            'blockNum', 'blockIdx', 'blockDim',
            'loopCount', 'loopIdx', 'iterCount', 'iterIdx',
            'coreNum', 'coreIdx',
            'GetBlockIdx', 'GetBlockNum'
        ]
        found_keywords = [kw for kw in tiling_keywords
                          if re.search(rf'\b{kw}\b', code, re.IGNORECASE)]

        details = [
            f"Loop structures: {loop_count} (for: {len(for_loops)}, while: {len(while_loops)}, do-while: {len(do_while_loops)})"
        ]
        if found_keywords:
            details.append(f"Tiling keywords found: {found_keywords[:5]}")

        # 判断是否是需要 tiling loop 的算子类型
        reduction_types = ["softmax", "reduction", "reduce", "layernorm", "batchnorm", "sum", "mean", "max", "min"]
        is_reduction_type = op_type.lower() in reduction_types

        # ===== 高置信度失败: 归约类算子完全无循环 =====
        if is_reduction_type and loop_count == 0:
            return {
                "passed": False,
                "confidence": "high",
                "has_tiling_loop": False,
                "loop_count": 0,
                "op_type": op_type,
                "details": [
                    f"CRITICAL: {op_type} operator typically requires tiling loop for large inputs, but NO loop found"],
                "hints_for_soft_check": []
            }

        # ===== 低置信度情况 =====
        # 有循环但无 tiling 关键词
        if loop_count > 0 and not found_keywords:
            hints_for_soft_check.append(
                f"Found {loop_count} loop(s) but no tiling keywords - verify loops handle data partitioning correctly"
            )

        # 归约类算子有循环但关键词不足
        if is_reduction_type and loop_count > 0 and len(found_keywords) < 2:
            hints_for_soft_check.append(
                f"{op_type} is a reduction operator - verify tiling loop correctly processes all data tiles"
            )

        # 未知算子类型
        if op_type.lower() == "unknown" and loop_count == 0:
            hints_for_soft_check.append(
                "No loops detected and operator type unknown - verify if tiling is needed for this operator"
            )

        return {
            "passed": True,
            "confidence": "high" if (found_keywords and loop_count > 0) else "medium",
            "has_tiling_loop": loop_count > 0 and bool(found_keywords),
            "loop_count": loop_count,
            "op_type": op_type,
            "details": details,
            "hints_for_soft_check": hints_for_soft_check
        }

class ErrorAnalyzer:
    def __init__(self, llm_config, knowledge_base_path="knowledge_base.json"):
        self.llm = llm_config
        self.kb_path = Path(knowledge_base_path)

        # [v0.9 新增] Plan 反思相关状态
        self._plan_revision_count = 0

        self.default_rules = "目前没有知识库，请根据报错自行分析。"  # 保底规则
        self.hard_checker = HardCheckVerifier()

    def generate_initial_plan(self, full_code: str, op_name: str) -> list:
        """
        [v0.9 重写] 生成初始计划时注入算子约束

        关键改进：
        1. 注入算子特定的约束（correct_approach / forbidden_approach）
        2. 明确禁止"逃避问题"的策略
        """
        print("  [Planner] Analyzing code context before planning...")

        # [Step 1] 代码画像分析 
        profile_result = self._llm_semantic_check(full_code)
        profile_text = profile_result["profile_text"]
        can_direct_strict = profile_result["can_direct_strict"]
        severity = profile_result["severity"]
        main_issues = profile_result["main_issues"]
        
        print(f"  [Planner] Code Profile Analysis Complete:")
        print(f"    - CAN_DIRECT_STRICT: {can_direct_strict}")
        print(f"    - SEVERITY: {severity}")
        print(f"    - MAIN_ISSUES: {main_issues if main_issues else 'None'}")
        
        print("  [Planner] Generating Global Repair Plan based on profile...")

        # 获取算子约束
        constraints = OPERATOR_CONSTRAINTS.get(op_name.lower(), {})
        # 构建约束部分
        constraints_section = self._build_constraints_section(constraints)

        # [Step 2] 根据画像结果决定 Plan 模板
        if can_direct_strict:
            # ========== 1 Step 方案: 直接 strict ==========
            plan_template_hint = """
## [Plan 结构指导 - 1 Step 方案]
根据代码画像分析，当前代码架构基本正确，可以**直接进入 strict 编译模式**。

**请生成 1 个 Step**:
- Step 1: **strict 模式** - 修复编译/运行时错误
  - mode: "strict"
  - retry_budget: 6
  - agent: 根据具体问题选择 (_fix_kernel / _fix_tiling / _fix_joint)

"""
        else:
            # ========== 2 Step 方案: semantic_only + strict ==========
            issues_hint = ""
            if main_issues:
                issues_hint = f"\n**需要解决的主要问题**:\n" + "\n".join([f"  - {issue}" for issue in main_issues])
            
            plan_template_hint = f"""
## [Plan 结构指导 - 2 Step 方案]
根据代码画像分析，当前代码存在架构问题，需要**先进行语义修复，再进行编译验证**。
{issues_hint}

**请生成 2 个 Step**:
- Step 1: **semantic_only 模式** - 修复架构/算法问题
  - mode: "semantic_only"
  - retry_budget: 4
  - agent: 建议使用 _fix_joint 或 _fix_kernel
  - goal: 针对上述主要问题进行修复

- Step 2: **strict 模式** - 编译验证和细节修复
  - mode: "strict"
  - retry_budget: 6
  - agent: 根据具体情况选择

"""

        # 原有的 prompt 构建逻辑，但在开头注入约束
        prompt = f"""
你是 Ascend C 算子调试专家。请为修复 {op_name} 算子生成 Debug Plan。

## [重要] Environment: 
CANN 8.1.rc1, Ascend 910B. Use strictly modern 'Ascend C' APIs (namespace AscendC). Avoid deprecated TBE or Tik syntax.

## [代码画像 (现状分析)]
{profile_text}
{constraints_section}

{plan_template_hint}

## [当前代码]
{full_code[:20000]}

## [规划原则]
1. **实事求是**: 
   - 必须结合**代码画像**和**前代码上下文**，在详细思考完成后，给出规划方案。
2. **简洁高效**: 根据'Plan 结构指导'，**只生成 1 或 2 个 Step**，不要过度设计。
3. **验证模式 (Verification Mode)**:
   - **semantic_only**: 修改架构，编译器可能报错，需要 LLM 人工验收。
   - **strict**: 代码应该能跑通，必须通过编译器验证。
4. **预算控制 (Budget)**:
   - 对于 semantic_only，预算填写为 3-4 次。
   - 对于 strict，预算通常为 5-7 次。

## [绝对禁区 (Forbidden)] (CRITICAL)
1. ❌ **严禁通过在 Host 端添加 `if (shape > limit) return error` 来规避显存溢出问题。**
   - 算子必须支持任意 Shape。如果 UB 不够，必须实现 Tiling（分块）。
2. ❌ 严禁删除 Tiling 参数（如 tileFeatureDim）来简化问题。
3. ✅ 如果检测到 'UB 溢出风险' ，**必须** 制定计划在 Kernel 内部实现循环切分。（例如`featureDim * sizeof(T) > UB_SIZE`）。

## [任务]
**严格按照上述 [Plan 结构指导] 生成 JSON List**，包含 **1 或 2 个步骤**。通常逻辑如下,**不要照抄**，请根据实际代码内容具体分析：
你的**核心任务**是debug一个算子，使其能够跑通，不要过度优化，增加复杂度。
- Step 1: **Host/Device 设计重构** (重点: Host/Device端代码功能是否和算子行为匹配？Host/Device端代码功能配合上是否匹配？)。Mode: semantic_only, retry_budget: 3。
    建议 Agent: _fix_joint
- Step 2: **Kernel 逻辑实现** (重点: 矢量计算, 流水线)。Mode: strict, retry_budget: 5。
    建议 Agent: _fix_kernel

**特别注意**:
1. **解决问题，不要逃避问题** - 禁止生成"添加上限检查拒绝输入"这类逃避策略，如果物理限制存在，要实现正确的算法来突破
2. 如果涉及"超大归约维"问题，Plan 必须包含"实现分块算法"的步骤
3. **宁可实现复杂但正确的方案，也不要简单但错误的方案**
4. acceptance_criteria 中不得包含 "if (dim > X) return FAILED" 这类验收条件

## [输出格式]
JSON format:
```json
[
  {{"step_id": "1", "goal": "...", "agent": "...", "mode": "...", "retry_budget": "...", "acceptance_criteria": [...]}}
]
```
## [要求]
1. **必须返回返回 JSON 列表**，（请务必使用 ```json 包裹）
2. 请务必先在 <think>...</think> 标签中推演代码的现状和修复路线。
3. **step_id**: step_id**必须要从1开始用阿拉伯数字**标号。
4. **goal**: goal**必须用自然语言**详细清晰的描述。
5. **agent**: agent的选择**必须是以下3个选项中的一个**："_fix_joint"（同时修复kernel和tiling代码）| "_fix_kernel"（仅修复kernel代码）| "_fix_tiling"（仅修复tiling代码）。
6. **mode**: mode的选择**必须是以下2个选项中的一个**："semantic_only" | "strict"。**最后一个step必须是strict** 
7. **retry_budget**: retry_budget**必须用阿拉伯数字**标号。
8. **acceptance_criteria**: acceptance_criteria 是对"goal"的具体验收标准**必须用自然语言**详细清晰的描述，条目不要过多。对于归约类算子，**必须包含上述"对齐相关检查点"中的内容**。 
    - acceptance_criteria 示例 **仅展示思考过程，务必根据实际情况填写，不要照抄**：
    请完成以下**强制性计算检查**。如果不涉及相关计算，请填 "N/A"。
    1. **算子类型与算法匹配检查 (Critical)**:
    - 算子类型: [Elemwise / Broadcast / Reduction / Softmax] ?
    - 是否存在归约轴 (Reduce Axis)? -> [YES/NO]
    - 如果是 Softmax/Reduction 且 `featureDim` 很大 (单行溢出):
        - 代码中是否实现了 **Tiling Loop (分块循环)** 或 **Welford 算法**? -> [YES/NO]
        - [逻辑陷阱]: 如果单行溢出且**没有**分块循环，即使 UB 计算结果显示 `< 192KB` (可能是因为你错误地除以了 `rowsPerCore`)，这也是 **FAILED**。
        - 结论: 算法实现是否匹配物理约束? -> [YES/NO]

    2. **显存安全检查 (UB Size Check)**:
    - 当前算子实现是否需要**支持**"超大输入"（比如 'uint32_t tileCols = 16384;'）? 
    - 找到代码中计算 UB 使用量的公式或变量 (如 `ubUsagePerCore`)。
    - 提取参数值: `featureDim` = ?, `Buffer数量` = ?, `TypeSize` = ?
    - 向量操作的 count 参数是否使用了固定对齐长度（如 tileCols）而非动态有效长度?
    - "DataCopy 长度是否 32 字节对齐"
    - "是否在 CopyIn 前对 buffer 进行了初始化填充"
    - **手动计算**: Total Bytes = featureDim * Buffer数量 * TypeSize + Extra
    - **阈值对比**: Total Bytes (手动计算结果) <= 192KB (196608 Bytes)? -> [YES/NO]

    3. **队列配对检查 (Queue Pairing)**:
    - Kernel 代码中 `AllocTensor` 出现的次数: ?
    - Kernel 代码中 `FreeTensor` 出现的次数: ?
    - 队列配合是否合理? -> [YES/NO]

    4. **接口参数合理性**:
    - Host Tiling 结构体成员数量: ?
    - Kernel `GET_TILING_DATA` 解析后使用的变量数量: ?
    - 是否功能上对齐? -> [YES/NO]
"""
        response, _ = self.llm.get_response(prompt)
        response = self._extract_think_content(response)
        
        if response is None:
            print("  [Planner Error] LLM returned no response")
            return self._get_fallback_plan()

        try:
            plan = parse_json(response)
            print(f"  [Planner Debug] Parsed Object Type: {type(plan)}")

            if isinstance(plan, dict) and 'steps' in plan:
                plan = plan['steps']
            elif isinstance(plan, dict):
                plan = [plan]

            if isinstance(plan, list) and len(plan) > 0:
                if len(plan) > 2:
                    print(f"  [Planner Warn] Plan has {len(plan)} steps, trimming to 2")
                    plan = plan[:2]
                # [v0.9.1 恢复] agent 纠错逻辑
                valid_agents = {"_fix_joint", "_fix_kernel", "_fix_tiling", "_fix_pybind"}
                correction_map = {
                    "fix_joint": "_fix_joint", "joint": "_fix_joint",
                    "fix_kernel": "_fix_kernel", "kernel": "_fix_kernel",
                    "fix_tiling": "_fix_tiling", "tiling": "_fix_tiling",
                    "fix_host": "_fix_tiling", "host": "_fix_tiling",
                    "_fix_host": "_fix_tiling"
                }
                

                for step in plan:
                    # 1. agent 纠错
                    raw_agent = step.get("agent", "").lower().strip()
                    if raw_agent in valid_agents:
                        pass  # 合法
                    elif raw_agent in correction_map:
                        step["agent"] = correction_map[raw_agent]
                        print(f"  [Planner] Auto-corrected agent: {raw_agent} -> {step['agent']}")
                    else:
                        print(f"  [Planner Warn] Unknown agent '{raw_agent}', fallback to _fix_joint")
                        step["agent"] = "_fix_joint"

                    # 2. [v0.9.1 新增] 确保 retry_budget 存在
                    if 'retry_budget' not in step:
                        mode = step.get('mode', 'strict')
                        step['retry_budget'] = 3 if mode == 'semantic_only' else 5
                        print(f"  [Planner] Auto-added retry_budget={step['retry_budget']} for step {step.get('step_id')}")
                    else:
                        # 确保 retry_budget 是整数
                        step['retry_budget'] = int(step['retry_budget'])
                    
                    # 3. [v0.9.4 新增] mode 字段验证和纠错
                    valid_modes = {"semantic_only", "strict"}
                    mode_correction_map = {
                        "semantic": "semantic_only",
                        "semanticonly": "semantic_only",
                        "semantic-only": "semantic_only",
                        "compile": "strict",
                        "compiler": "strict",
                        "compilation": "strict",
                    }
                    raw_mode = str(step.get("mode", "")).lower().strip()
                    if raw_mode in valid_modes:
                        step["mode"] = raw_mode  # 确保小写
                    elif raw_mode in mode_correction_map:
                        step["mode"] = mode_correction_map[raw_mode]
                        print(f"  [Planner] Auto-corrected mode: {raw_mode} -> {step['mode']}")
                    else:
                        # 根据 step 位置决定默认 mode
                        # 最后一个 step 必须是 strict（来自 prompt 要求）
                        try:
                            is_last = (plan.index(step) == len(plan) - 1)
                        except ValueError:
                            is_last = True
                        step["mode"] = "strict" if is_last else "semantic_only"
                        print(f"  [Planner Warn] Unknown mode '{raw_mode}', fallback to {step['mode']}")

                # 确保最后一个 Step 是 strict    
                if plan[-1].get('mode') != 'strict':
                    print(f"  [Planner Warn] Forcing last step to strict mode")
                    plan[-1]['mode'] = 'strict'
                    plan[-1]['retry_budget'] = max(5, int(plan[-1].get('retry_budget', 5)))
                
                # 验证基本结构 - 检查所有必要字段
                missing_fields = []
                for field in ["step_id", "agent", "goal", "mode", "acceptance_criteria"]:
                    if field not in plan[0]:
                        missing_fields.append(field)
                
                if not missing_fields:
                    # [v0.9 保留] 验证 Plan 不违反元验收标准
                    validated_plan = self._validate_plan_against_meta_criteria(plan, op_name)
                    return validated_plan
                else:
                    print(f"  [Planner] Missing required fields: {missing_fields}. Using fallback.")

            print("  [Planner] Output is valid JSON but not a valid Plan list. Using fallback.")
        except Exception as e:
            print(f"  [Planner Error] Failed to parse plan: {e}")

        return self._get_fallback_plan(can_direct_strict)



    # =========================================================================
    # [v0.9 新增] 验证 Plan 不违反元验收标准
    # =========================================================================
    def _validate_plan_against_meta_criteria(self, plan: list, op_name: str) -> list:
        """
        验证 Plan 是否违反元验收标准
        如果违反，标记需要修正
        """
        constraints = OPERATOR_CONSTRAINTS.get(op_name.lower(), {})

        for step in plan:
            goal = step.get('goal', '')
            criteria = step.get('acceptance_criteria', [])

            # 检查 goal 是否包含逃避模式
            for pattern in AVOIDANCE_PATTERNS:
                if re.search(pattern, goal, re.IGNORECASE):
                    print(f"  ⚠️ [Meta Validation] Step {step.get('step_id')} Goal 包含逃避模式: {pattern}")
                    step['_needs_revision'] = True
                    step['_violation'] = f"Goal 包含逃避模式: {pattern}"
                    break

            # 检查 acceptance_criteria
            if not step.get('_needs_revision'):
                for criterion in criteria:
                    for pattern in AVOIDANCE_PATTERNS:
                        if re.search(pattern, str(criterion), re.IGNORECASE):
                            print(f"  ⚠️ [Meta Validation] Step {step.get('step_id')} 验收标准包含逃避模式")
                            step['_needs_revision'] = True
                            step['_violation'] = f"验收标准包含逃避模式: {pattern}"
                            break
                    if step.get('_needs_revision'):
                        break
        return plan

    # =========================================================================
    # [v0.9 新增] Plan 反思机制
    # =========================================================================
    def reflect_on_plan(self, current_plan: list, execution_history: list,
                        failed_patterns: list, op_name: str) -> dict:
        """
        [v0.9 新增] Plan 反思机制

        当检测到以下情况时触发：
        1. 连续多次失败
        2. 检测到"逃避模式"
        3. 达到一定迭代数仍未解决
        4. substeps 无法收敛

        Returns:
            {
                "should_revise_plan": bool,
                "revised_plan": list (if should_revise),
                "reflection_reason": str
            }
        """
        constraints = OPERATOR_CONSTRAINTS.get(op_name.lower(), {})

        # 分析失败历史
        failure_analysis = self._analyze_failure_patterns(execution_history)

        prompt = f"""
你是 Ascend C 算子调试专家。当前 Debug 过程遇到困难，请进行反思。

## [当前 Plan]
{json.dumps(current_plan, indent=2, ensure_ascii=False)}

## [执行历史 (最近5次)]
{json.dumps(execution_history[-5:] if execution_history else [], indent=2, ensure_ascii=False)}

## [失败模式分析]
{failure_analysis}

## [算子约束]
正确方向: {constraints.get('correct_approach', [])}
禁止方向: {constraints.get('forbidden_approach', [])}

## [反思问题]
1. 当前 Plan 的方向是否正确？是在"解决问题"还是"逃避问题"？
2. 是否需要修正 Plan？如果是，应该如何修正？
3. 有没有遗漏的关键步骤（如实现分块算法）？

## [要求]
1. should_revise_plan: 综合反思内容，是否真的需要revise plan
2. reflection_reason: 如果需要revise plan，具体的原因是什么？
3. revised_plan: 制定的 revise plan 必须和 [当前 Plan] 保持相同格式，**steps 数量只能为 1或者2 个**。step_id**必须要从1开始用阿拉伯数字**标号。
**【重要】最后一个 step 的 mode 必须是 "strict"**，确保能通过编译器验证。

## [Plan 结构指导 - 1 Step 方案]
根据代码画像分析，当前代码架构基本正确，可以**直接进入 strict 编译模式**。

## [revised_plan 结构指导]
**1个Step 方案**: 当前Plan架构基本正确，可以**直接进入 strict 编译模式**。
**生成 1 个 Step**:
- Step 1: **strict 模式** - 修复编译/运行时错误
  - goal: 针对上述主要问题进行修复
  - agent: 根据具体情况选择 (_fix_kernel / _fix_tiling / _fix_joint)
  - mode: "strict"
  - retry_budget: 6
  - acceptance_criteria: 对"goal"的具体验收标准**必须用自然语言**详细清晰的描述。

**2个Step 方案**: 当前Plan架构存在严重问题，需要**先进行语义修复，再进行编译验证**。
**请生成 2 个 Step**:
- Step 1: **semantic_only 模式** - 修复架构/算法问题
  - goal: 针对上述主要问题进行修复
  - agent: 建议使用 _fix_joint 或 _fix_kernel
  - mode: "semantic_only"
  - retry_budget: 4
  - acceptance_criteria: 对"goal"的具体验收标准**必须用自然语言**详细清晰的描述。

- Step 2: **strict 模式** - 编译验证和细节修复
  - goal: 针对上述主要问题进行修复
  - agent: 根据具体情况选择 (_fix_kernel / _fix_tiling / _fix_joint)
  - mode: "strict"
  - retry_budget: 6
  - acceptance_criteria: 对"goal"的具体验收标准**必须用自然语言**详细清晰的描述。

## [输出格式]
```json
{{
    "should_revise_plan": true/false,
    "reflection_reason": "反思原因",
    "revised_plan": [...] // 如果 should_revise_plan 为 true，返回完整的新 Plan
}}
```
"""

        response, _ = self.llm.get_response(prompt)
        response = self._extract_think_content(response)

        try:
            result = parse_json(response)
            if not isinstance(result, dict):
                return {"should_revise_plan": False, "reflection_reason": "解析结果不是字典"}
            # [新增] 确保关键字段存在
            if 'should_revise_plan' not in result:
                result['should_revise_plan'] = False
            if 'reflection_reason' not in result:
                result['reflection_reason'] = "LLM 未提供原因"
            if 'revised_plan' not in result:
                result['revised_plan'] = []

            # 类型强制转换
            result['should_revise_plan'] = bool(result.get('should_revise_plan'))

            if result['should_revise_plan'] and isinstance(result.get('revised_plan'), list):
                if len(result['revised_plan']) > 2:
                    print(f"  [Reflection] Trimming revised_plan from {len(result['revised_plan'])} to 2 steps")
                    result['revised_plan'] = result['revised_plan'][:2]

            # 强制最后一个 step 为 strict 模式
            if len(result['revised_plan']) > 0:
                last_step = result['revised_plan'][-1]
                if last_step.get('mode') != 'strict':
                    print(f"  [Reflection] ⚠️ Forcing last step to strict mode (was: {last_step.get('mode')})")
                    last_step['mode'] = 'strict'
                    # 确保 retry_budget 足够
                    if 'retry_budget' not in last_step or int(last_step.get('retry_budget', 3)) < 5:
                        last_step['retry_budget'] = 5
                
                result['revised_plan'] = self._validate_plan_against_meta_criteria(
                    result['revised_plan'], op_name
                )

            return result
        except Exception as e:
            print(f"  [Reflection Error] {e}")
            return {"should_revise_plan": False, "reflection_reason": f"解析失败: {e}", "revised_plan": []}

    def _analyze_failure_patterns(self, history: list) -> str:
        """分析失败模式"""
        if not history:
            return "无历史记录"

        patterns = []
        for record in history[-5:]:
            diag = record.get('diagnosis', '')
            strat = record.get('strategy', '')
            step_id = record.get('step_id', 'N/A')
            patterns.append(f"- Step {step_id}: 诊断={diag[:200]}... 策略={strat[:200]}...")

        return "\n".join(patterns) if patterns else "无失败模式"

    def _get_fallback_plan(self, can_direct_strict: bool = True):
        """
        保底计划
        - can_direct_strict=True  → 1 Step strict
        - can_direct_strict=False → 2 Step (semantic_only + strict)
        """
        if can_direct_strict:
            print("  [Planner] Using Fallback Plan: 1 Step (Strict Mode).")
            return [{
                "step_id": "1",
                "goal": "Fix compilation and runtime errors (Fallback)",
                "agent": "_fix_joint",
                "mode": "strict",
                "retry_budget": 5,
                "acceptance_criteria": ["Compile Success", "Run Success"]
            }]
        else:
            print("  [Planner] Using Fallback Plan: 2 Steps (Semantic + Strict).")
            return [
                {
                    "step_id": "1",
                    "goal": "Fix architecture and algorithm issues (Fallback)",
                    "agent": "_fix_joint",
                    "mode": "semantic_only",
                    "retry_budget": 3,
                    "acceptance_criteria": ["Architecture logic is correct", "Algorithm matches operator requirements"]
                },
                {
                    "step_id": "2",
                    "goal": "Verify compilation and fix remaining issues (Fallback)",
                    "agent": "_fix_joint",
                    "mode": "strict",
                    "retry_budget": 5,
                    "acceptance_criteria": ["Compile Success", "Run Success"]
                }
            ]


    def _extract_think_content(self, raw_response: str | None) -> str | None:
        """剥离 <think> 标签，只返回 JSON 部分，并打印思考过程"""
        if raw_response is None:
            print("  [Analyzer] No response from LLM.")
            return None
            
        else:
            if "<think>" in raw_response and "</think>" in raw_response:
                parts = raw_response.split("</think>")
                thought = parts[0].replace("<think>", "").strip()
                content = parts[1].strip()

                # 打印思考过程，方便调试观察 Planner 是怎么想的
                print(f"\n  🧠 [Analyzer/Planner Thought]:\n{thought}\n")
                # print(f"\n  🧠 [Analyzer/Planner Thought]:\n目前不打印\n")
                return content
        return raw_response

    # =========================================================================
    # [v0.8 重写] Auditor Capability: 混合验证
    # =========================================================================
    def audit_step(self, step_info: dict, full_code: str, context: dict = None) -> dict:
        """
        [v0.8] 混合验证: 硬性检查 + Hints 传递 + LLM 软性检查
        [v0.9 增强] 在原有逻辑之前，先检查元验收标准
        改进点:
        1. 硬检查采用"宁缺毋滥"策略，只有高置信度才报 FAILED
        2. 低置信度产生 hints_for_soft_check，传递给软检查重点验证
        3. 软检查 prompt 中加入疑点提示
        """
        print(f"  [Auditor] Auditing Step {step_info.get('step_id', 'unknown')}...")

        # [v0.9 新增] 首先检查步骤是否违反元验收标准
        if step_info.get('_needs_revision'):
            return {
                "status": "PLAN_INVALID",
                "score": 0,
                "reason": f"步骤违反元验收标准: {step_info.get('_violation', 'unknown')}",
                "sub_step_suggestion": "请修正 Plan 方向，实现正确的算法而非逃避问题"
            }

        # 初始化结果
        results = {
            "hard_checks": [],
            "soft_check": None
        }
        all_hard_passed = True
        hard_check_score = 0
        total_hard_checks = 0

        # [v0.8新增] 收集所有 hints
        all_hints_for_soft_check = []

        # 提取 acceptance_criteria (兼容新旧格式)
        criteria = step_info.get('acceptance_criteria', {})
        if isinstance(criteria, list):
            # [Fix] 遇到旧格式(纯文本列表)时，默认开启所有硬性检查
            # 这样既兼容了旧 Prompt，又激活了 v0.8 的强校验能力
            default_hard_checks = [
                {"type": "ub_size_check"},  # 检查显存溢出
                {"type": "queue_pairing"},  # 检查队列配对
                {"type": "tiling_param_alignment"},  # 检查参数对齐
                {"type": "tiling_loop_exists"}  # 检查循环结构
            ]
            criteria = {
                "hard_checks": default_hard_checks,
                "soft_checks": criteria  # 原有的文本作为软性标准
            }

        hard_checks = criteria.get('hard_checks', [])
        soft_checks = criteria.get('soft_checks', [])

        # 准备代码上下文
        if context is None:
            context = {}
        kernel_src = context.get('kernel_src', '')
        tiling_src = context.get('tiling_src', '')

        # 尝试从 step_info 获取算子类型
        op_type = step_info.get('op_type', 'unknown')
        if op_type == 'unknown':
            # 尝试从 goal 中推断
            goal = step_info.get('goal', '').lower()
            for op in ['softmax', 'layernorm', 'reduction', 'reduce']:
                if op in goal:
                    op_type = op
                    break

        # =====================================================================
        # Phase 1: 执行硬性检查 (宁缺毋滥)
        # =====================================================================
        print(f"  [Auditor] Running {len(hard_checks)} hard checks (conservative mode)...")

        for check in hard_checks:
            check_type = check.get('type', 'unknown')
            total_hard_checks += 1
            result = None

            try:
                if check_type == 'ub_size_check':
                    max_bytes = check.get('max_bytes', 196608)
                    result = self.hard_checker.check_ub_size(kernel_src, max_bytes)

                elif check_type == 'queue_pairing':
                    result = self.hard_checker.check_queue_pairing(kernel_src)

                elif check_type == 'tiling_param_alignment':
                    result = self.hard_checker.check_tiling_param_alignment(tiling_src, kernel_src)

                elif check_type == 'tiling_loop_exists':
                    check_op_type = check.get('op_type', op_type)
                    result = self.hard_checker.check_tiling_loop_exists(kernel_src, check_op_type)

                else:
                    result = {
                        "passed": True,
                        "confidence": "low",
                        "details": [f"Unknown check type: {check_type}, skipped"],
                        "hints_for_soft_check": [f"Unknown check '{check_type}' - manual review needed"]
                    }

            except Exception as e:
                result = {
                    "passed": True,  # 检查出错时放行
                    "confidence": "low",
                    "details": [f"Check execution error: {str(e)}"],
                    "hints_for_soft_check": [f"Hard check '{check_type}' failed to execute - needs manual review"]
                }

            # 记录结果
            check_result = {
                "type": check_type,
                **result
            }
            results["hard_checks"].append(check_result)

            # [v0.8.1] 收集 hints
            hints = result.get("hints_for_soft_check", [])
            if hints:
                all_hints_for_soft_check.extend(hints)

            # 判断是否通过
            confidence = result.get("confidence", "low")
            if result.get("passed"):
                hard_check_score += 1
                status_icon = "✅" if confidence == "high" else "⚠️"
                print(f"    {status_icon} [{check_type}] PASSED (confidence: {confidence})")
                if hints:
                    print(f"       └─ Hints: {hints[0][:80]}...")
            else:
                all_hard_passed = False
                print(f"    ❌ [{check_type}] FAILED (confidence: {confidence})")
                print(f"       └─ {result.get('details', ['Unknown'])[0]}")

        # =====================================================================
        # Phase 2: 如果硬性检查(高置信度)失败，直接返回 FAILED
        # =====================================================================
        if not all_hard_passed:
            failed_checks = [c for c in results["hard_checks"] if not c.get("passed")]
            first_failure = failed_checks[0]

            suggestion_map = {
                "ub_size_check": "Reduce UB memory usage by decreasing tile size or buffer count",
                "queue_pairing": "Ensure every AllocTensor has a corresponding FreeTensor",
                "tiling_param_alignment": "Align Tiling struct members with Kernel GET_TILING_DATA usage",
                "tiling_loop_exists": "Implement tiling loop to process data in chunks for large inputs"
            }
            suggestion = suggestion_map.get(
                first_failure.get("type"),
                f"Fix {first_failure.get('type')} issue"
            )

            base_score = 30
            if total_hard_checks > 0:
                hard_score = int(hard_check_score / total_hard_checks * 30)
            else:
                hard_score = 30

            return {
                "status": "FAILED",
                "score": base_score + hard_score,
                "reason": f"Hard check failed: {first_failure.get('type')} - {first_failure.get('details', ['Unknown'])[0]}",
                "sub_step_suggestion": suggestion,
                "details": results
            }

        print(f"  [Auditor] All hard checks passed ({hard_check_score}/{total_hard_checks})")

        # 显示收集到的 hints
        if all_hints_for_soft_check:
            print(f"  [Auditor] Collected {len(all_hints_for_soft_check)} hints for soft check")

        # =====================================================================
        # Phase 3: 执行 LLM 软性检查 (带 hints)
        # =====================================================================
        if soft_checks or all_hints_for_soft_check:
            print(f"  [Auditor] Running LLM soft check with {len(soft_checks)} criteria + {len(all_hints_for_soft_check)} hints...")

            # [v0.8.1] 传递 hints 给软检查
            llm_result = self._llm_soft_audit(
                step_info,
                full_code,
                soft_checks,
                additional_hints=all_hints_for_soft_check  # 新参数
            )
            results["soft_check"] = llm_result

            if llm_result.get("status") != "PASSED":
                final_score = 50 + (llm_result.get("score", 0) // 2)
                return {
                    "status": "FAILED",
                    "score": final_score,
                    "reason": llm_result.get("reason", "LLM audit failed"),
                    "sub_step_suggestion": llm_result.get("sub_step_suggestion", "Review code logic"),
                    "details": results
                }

            print(f"  [Auditor] LLM soft check PASSED with score {llm_result.get('score', 0)}")

        # =====================================================================
        # Phase 4: 全部通过
        # =====================================================================
        return {
            "status": "PASSED",
            "score": 90 + (hard_check_score if total_hard_checks > 0 else 0),
            "reason": "All checks passed",
            "details": results
        }


    def _llm_soft_audit(self, step_info: dict, full_code: str, soft_checks: list, additional_hints: list = None) -> dict:
        """
        [v0.8.1 修改] LLM 软性审计 - 接收硬检查的 hints

        Args:
            step_info: 步骤信息
            full_code: 完整代码
            soft_checks: 软性检查条件列表
            additional_hints: [新增] 来自硬检查的疑点提示
        """
        if additional_hints is None:
            additional_hints = []

        criteria_str = json.dumps(soft_checks, indent=2, ensure_ascii=False) if soft_checks else "无特定软性标准"

        # [v0.8.1] 构建 hints 部分
        hints_section = ""
        if additional_hints:
            hints_list = "\n".join([f"  - {hint}" for hint in additional_hints])
            hints_section = f"""
## [重点验证] 硬性检查疑点 (来自 HardCheckVerifier)
以下是程序化检查中置信度较低的疑点，请**特别关注**并给出判断：
{hints_list}
"""

        prompt = f"""
你是一名严格的代码审计员 (Auditor)。
当前任务是 Step {step_info.get('step_id', 'unknown')}: {step_info.get('goal', 'Unknown goal')}。

## [重要] Environment: 
CANN 8.1.rc1, Ascend 910B. Use strictly modern 'Ascend C' APIs (namespace AscendC). Avoid deprecated TBE or Tik syntax.

## [验收标准] (来自 Planner)
{criteria_str}
{hints_section}

## [待审计代码]
{full_code}

## [审计思维链 (CoT)]
请逐条核对验收标准，并特别关注上述疑点（如有），判断代码是否满足要求。
<think>
标准1：满足/不满足，因为...
标准2：满足/不满足，因为...
疑点1：确认无问题/确实有问题，因为...
...
</think>

## [输出格式]
JSON Only:
{{
    "status": "PASSED" | "FAILED",
    "score": 0-100,
    "reason": "详细说明原因，即使前面分析过了也要添加这一内容,不超过500个字符",
    "sub_step_suggestion": "如果 FAILED，给出修复建议，不超过300个字符。"
}}

## [要求]
1. 请先在 <think>...</think> 标签中逐条核对
2. **status**: 只有全部标准都满足才能 PASSED
3. **score**: 满足标准的百分比
4. **reason**: 详细说明原因，即使前面分析过了也要添加这一内容
"""

        response, _ = self.llm.get_response(prompt)
        response = self._extract_think_content(response)

        default_result = {
            "status": "FAILED",
            "score": 50,
            "reason": "LLM audit output parsing failed",
            "sub_step_suggestion": "Retry implementation"
        }

        try:
            res = parse_json(response)
            if not isinstance(res, dict):
                print(f"  [Auditor Error] LLM output is not a dict: {type(res)}")
                return default_result

            status_raw = res.get("status", "FAILED")
            if "pass" in str(status_raw).lower():
                res["status"] = "PASSED"
            else:
                res["status"] = "FAILED"
                if "reason" not in res:
                    res["reason"] = "Unknown reason (LLM missed 'reason' field)"
                if "sub_step_suggestion" not in res:
                    res["sub_step_suggestion"] = "Review and fix the failing criteria"

            return res

        except Exception as e:
            print(f"  [Auditor Exception] {e}")
            return default_result


    # =========================================================================
    # Existing Capability: 错误诊断 (保留给 Executor 使用)
    # =========================================================================
    def _load_knowledge_base(self) -> str:
        """加载外部知识库，如果不存在则使用默认值"""
        if self.kb_path.exists():
            try:
                with open(self.kb_path, "r", encoding="utf-8") as f:
                    rules = json.load(f)
                    kb_str = ""
                    for idx, rule in enumerate(rules):
                        kb_str += f"{idx + 1}. **【{rule['title']}】**\n"
                        kb_str += f"   - **特征**: {rule['feature']}\n"
                        kb_str += f"   - **原因**: {rule['reason']}\n"
                        kb_str += f"   - **对策**: {rule['fix']}\n"
                        # [Fixed] 这里的名称改为 Category Tag，避免与 Output 中的 suggestion_type (Action) 混淆
                        kb_str += f"   - **Category Tag**: \"{rule['type']}\"\n\n"
                    return kb_str
            except Exception as e:
                print(f"[Analyzer Warn] Load KB failed: {e}, using default.")
        return self.default_rules

    def _llm_semantic_check(self, code_snippet: str) -> str:
        """
        [LLM 先验逻辑核心]
        不依赖报错日志，仅让 LLM 阅读代码，分析算子性质和 Tiling 完备性。
        这是一种“代码体检”，用于在报错发生前（或报错模糊时）发现架构缺陷。
        """
        prompt = f"""
你是一名 Ascend C 算子架构师。请对下方的工程代码（Host Tiling + Kernel + Pybind）进行**静态代码审计**。
当前代码存在一些问题
请忽略细枝末节的语法错误，专注于**架构逻辑**、**Tiling 合理性**和**潜在风险**。

## [重要] Environment: 
CANN 8.1.rc1, Ascend 910B. Use strictly modern 'Ascend C' APIs (namespace AscendC). Avoid deprecated TBE or Tik syntax.

## [待审计代码]
{code_snippet}

## [审计维度]
请从以下4个维度简要分析：
1.  **算子行为画像 (Operator Profile)**: 
    - 它是做什么的？(例如: 简单搬运(Elemwise)、数学计算、pooling操作、复杂归约(Reduction/Softmax)、矩阵运算等)。
    - 它的输入和输出是什么？输入和输出分别有多少个维度？是什么数据类型？
    - 该算子实现的难点或者容易出错的地方是什么？
    - **关键判断**: 该算子是否需要保持某个维度的完整性？（例如 Softmax 必须在 Reduce 轴保持完整，或者使用复杂的分块算法）。

2.  **设计合理性推演 (Ideal vs. Actual)**: 
    - **理想设计**: 针对此类算子和 Ascend 910B (UB=192KB)，基于经验或者example， **正确的 Tiling 策略应该是什么**？(例如：Softmax 应该优先切分 Batch 轴；如果 Feature 轴过大，必须做内部分块)。对应的Kernel代码又该如何实现？
    - **现状核查**: 
        - Kernel 代码中是否按照“理想设计”实现？
            - **[关键检查]**: 代码实现是否会导致计算错误？
            - **[关键检查]**: 向量操作和标量操作以及对应的参数使用是否正确？
            - **[关键检查]**: workBuffer等细节的使用是否正确？
            - **[关键检查] DataCopy 同步安全**: 
                * TQue（VECIN/VECOUT）有 EnQue/DeQue 自动同步?
                * TBuf（VECCALC）的 DataCopy 是**异步的**，无内置同步。 检查使用是否安全？
                * 检查模式：`xxxBuf.Get<T>()` → `DataCopy` → 直接使用 = **危险！**
                * 特别关注 weight/bias/gamma/beta 等参数的加载方式
            - **[关键检查] GM 地址对齐**: 偏移计算是否保证 32 字节对齐？
            - **[关键检查]**: 边缘情况处理是否安全？
        - Host 代码中是否按照“理想设计”进行了切分？
            - **[关键检查]**: 检查 Host 端的输出形状推导函数（InferShape），看它是否根据算子的属性（步长 stride、填充 padding）正确计算了输出张量的形状。
            - **[关键检查]**: Host 端计算出的切分参数，在 Kernel 代码中**真的被使用到了吗**？
            - **[关键检查]**: 是否存在“单行数据直接撑爆 UB”的风险？
        - Pybind 代码是否正确实现？
            - **[关键检查]**: Pybind 代码是否在维度上正确？
        - 整体检查: 
            - **[关键检查]**: 当前算子质量如何？
            - **[关键检查]**: 阻碍算子成功的根本原因是什么？
            
3.  **内存与 Tiling 安全性**: 
    - Kernel 内部是否申请了LocalTensor？尾块处理是否安全？
    - Host 端的 Tiling 策略是否健壮？ 

4.  **接口一致性**: 
    - Kernel 的函数签名与 Host Tiling 传递的参数是否在数量/类型上大概一致？

## [核心判断 - 请明确回答]
**CAN_DIRECT_STRICT**: 基于以上分析，该代码是否可以**直接进入 strict 编译模式**？
- 如果代码架构基本正确，只有小问题（语法、对齐等编译器可以发现的问题），回答: **YES**
- 如果代码存在严重架构问题（算法错误、Tiling 脱节、UB 溢出风险等需要重新设计的问题），回答: **NO**

## [输出格式]
请输出一段 300 字以内的【代码审计报告】。
如果当前代码实现没有严重问题，则明确说明：代码质量高，可以直接采取strict模式。
如果发现以下情况，或者其他严重问题，必须在报告开头用 **[Risk Warning]** 标记，**明确指出**正确的做法是什么？**更明智的修复策略**是`_fix_tiling`还是`_fix_kernel`：
- **逻辑脱节**: Host 做了切分计算，但 Kernel 没用。
- **物理超限**: 单行数据过大，且未做特殊处理。
- **策略错误**: 对归约轴进行了错误的线性切分导致计算逻辑破坏。
**报告末尾必须包含以下格式的判断**:
```
[VERDICT]
CAN_DIRECT_STRICT: YES/NO
SEVERITY: none/minor/major
MAIN_ISSUES: 问题1; 问题2; ... (如果没有问题则填 N/A)
```
"""
        # 这里使用 temperature=0.1 确保分析稳定
        response, _ = self.llm.get_response(prompt, temperature=0.1)
        profile_text = response.strip()
        
        # 解析结构化结果
        can_direct_strict = True
        severity = "none"
        main_issues = []
        
        # 解析 [VERDICT] 部分
        verdict_match = re.search(r'\[VERDICT\](.*?)(?:\n\n|\Z)', profile_text, re.DOTALL)
        if verdict_match:
            verdict_text = verdict_match.group(1)
            
            # 解析 CAN_DIRECT_STRICT
            if re.search(r'CAN_DIRECT_STRICT\s*:\s*NO', verdict_text, re.IGNORECASE):
                can_direct_strict = False
            
            # 解析 SEVERITY
            severity_match = re.search(r'SEVERITY\s*:\s*(\w+)', verdict_text, re.IGNORECASE)
            if severity_match:
                severity = severity_match.group(1).lower()
                if severity not in ["none", "minor", "major"]:
                    severity = "minor"
            
            # 解析 MAIN_ISSUES
            issues_match = re.search(r'MAIN_ISSUES\s*:\s*(.+?)(?:\n|$)', verdict_text, re.IGNORECASE)
            if issues_match:
                issues_str = issues_match.group(1).strip()
                if issues_str.upper() != "N/A":
                    main_issues = [i.strip() for i in issues_str.split(';') if i.strip()]
        
        # 如果没有找到 [VERDICT]，基于关键词判断
        if "[Risk Warning]" in profile_text or "[RISK WARNING]" in profile_text:
            can_direct_strict = False
            if severity == "none":
                severity = "major"
        
        return {
            "profile_text": profile_text,
            "can_direct_strict": can_direct_strict,
            "main_issues": main_issues,
            "severity": severity
        }

    def _build_constraints_section(self, constraints: dict) -> str:
        """构建算子约束部分的 Prompt 文本"""
        if not constraints:
            return ""
        
        correct = "\n".join([f"  - {c}" for c in constraints.get('correct_approach', [])])
        forbidden = "\n".join([f"  - ❌ {c}" for c in constraints.get('forbidden_approach', [])])
        alignment_hints = constraints.get('acceptance_criteria_hints', [])
        alignment_hints_str = "\n".join([f"  - {h}" for h in alignment_hints]) if alignment_hints else "  - (无特殊对齐要求)"
        
        return f"""
## [算子特化约束 - 补充参考]
**算子类型**: {constraints.get('category', 'unknown')}
**问题本质**: {constraints.get('problem_nature', 'N/A')}

**正确方向 (MUST)**:
{correct}

**禁止方向 (MUST NOT)**:
{forbidden}

**算法提示**: {constraints.get('algorithm_hint', 'N/A')}

**必需的 Tiling 参数**: {constraints.get('required_tiling_params', [])}

**对齐相关检查点 (务必加入 acceptance_criteria)**:
{alignment_hints_str}

"""

    def analyze(self, error_info: dict, code_snippet: str, failed_diagnoses: list = None) -> dict:
        raw_error = str(error_info.get("error", ""))
        if len(raw_error) > 2000:
            raw_error = raw_error[:1000] + "\n...[省略中间日志]...\n" + raw_error[-1000:]
        # 动态加载当前的知识库
        knowledge_base_content = self._load_knowledge_base()
        # [NEW] 阶段一：LLM 语义画像 (Pre-Analysis)
        # 关键：让 LLM 先“理解”代码在干什么，而不是只盯着报错看。
        print("  [Analyzer] Performing LLM Semantic Check (Code Audit)...")
        semantic_profile = self._llm_semantic_check(code_snippet)
        # print(f"  [Audit Report]: {semantic_profile[:400]}...")  # 打印部分日志
        print(f"  [Audit Report]: {semantic_profile}")  # 打印日志

        # ============================================
        # [v0.9.4 新增] 构建"已失败的修复方向"提示
        # ============================================
        failed_diagnoses_section = ""
        if failed_diagnoses and len(failed_diagnoses) > 0:
            recent_failed = failed_diagnoses[-5:]  # 只取最近 5 条
            failed_list = "\n".join([f"  {i+1}. {d}" for i, d in enumerate(recent_failed)])
            failed_diagnoses_section = f"""
## 已尝试但失败的修复方向
以下诊断/策略已经尝试过但**问题依然存在**，说明这些方向可能只触及表面：
{failed_list}

**请注意**:
1. **深入分析**为什么这些修复没有生效, 反复修正不对的根本是什么？
2. 考虑是否存在**更深层的根因**或**多个问题叠加**
3. 如果修复方向不正确或者没有触及根本 -> **避免重复**这些已失败的方向; 如果修复方向正确 -> 保持并继续尝试

"""

        # [NEW] 阶段二：结合报错进行诊断
        prompt = f"""
你是一名资深的 C++ 编译器与 Ascend C 算子开发专家。请结合【专家知识库】、【代码审计报告】和【实际报错信息】，对当前问题进行精准诊断。
## [重要] Environment: 
CANN 8.1.rc1, Ascend 910B. Use strictly modern 'Ascend C' APIs (namespace AscendC). Avoid deprecated TBE or Tik syntax.

## [专家知识库 - 常见错误特征 & 修复方案]
{knowledge_base_content}
(注意：上述专家分析是基于历史经验的总结，必须高度重视。但是**不保证一定正确**，你必须结合 1. "[历史分析报告]"; 2. "[代码审计报告 (先验知识)]" 3. "[报错现场]" 4. "[完整工程代码上下文]" 综合分析，寻找代码错误的根本原因，并制定修改的策略。)


## [代码审计报告 (先验知识)]
**这是对代码逻辑的独立分析，请高度重视其中的[Risk Warning]：**
{semantic_profile}

## [历史分析报告]
**这是对代码debug流程历史的分析，请高度重视**
{failed_diagnoses_section}

## [报错现场]
阶段: {error_info.get('stage')}
日志摘要: 
{raw_error}

## [完整工程代码上下文]
(这里包含了 Kernel、Host Tiling 和 Pybind 的完整源码，请仔细阅读)
{code_snippet}

## [推理任务]
请像一名资深 Ascend C 算子开发专家一样精准分析问题，并给出 JSON 格式的debug诊断书。**报错是表象，审计报告是体质，知识库是病历。**
你必须**结合 1. "[历史分析报告]"; 2. "[代码审计报告 (先验知识)]" 3. "[报错现场]" 4. "[完整工程代码上下文]" 综合分析。**
1. **Diagnosis (诊断)**: 发生了什么错误？(如果是知识库中的错误，请明确指出是哪一类，例如：命中规则[归约维保序切分], [DataCopy GM 地址对齐约束]... 如果命中多个规则，请填写**全部命中规则**中的 "title")
    - 如果报错是 **编译错误 (Compile Error)**: 重点检查语法、类型匹配、API 调用、Pybind 接口。
    - 如果报错是 **运行时错误 (Runtime/Correctness Error)**:
        - 可能有多种根因，需要**综合分析**；
        - 若【审计报告】提示 "Tiling Unsafe" 且报错涉及 Timeout/Overflow -> 高概率是 **Tiling 问题**。
        - 若【审计报告】提示 "Logic Complex" 且报错涉及数值错误 -> 高概率是 **Kernel 逻辑问题**。

2. **Strategy (策略)**: 历史策略是否正确？思考之前的修复为什么没有生效。下一步具体怎么改？必须给出代码级别的指导，用**自然语言**描述。
    - **[综合分析]**: 请务必结合[历史分析报告]，报错信息和代码上下的内容分析，严禁臆造。
    - **[精准定位]**: 请根据[历史分析报告]，报错信息和代码上下定位到具体文件。如果不确定，可以跳过，严禁臆造。
    - **[变量名引用]**: 严禁臆造变量名！
        - **必须使用代码中实际存在的变量名**。

3. **Suggestion_type (Core Decision)**: 
   **必须**从以下4个方法名中选择一个，决定调用哪个 Agent 进行修复：
   - `_fix_tiling`: 
     * **[参数数值调整]**: 仅当明确是 **UB 容量物理溢出** (Allocated > 192KB) 且 Kernel 逻辑本身看似正确（已包含分块循环）时选择。
     * **[Host逻辑错误]**: 当 Host 端计算 Tiling 参数的**公式**有误（如除以0、未向上对齐、BlockDim计算错误）时选择。
     * **[注意]**: 如果报错是 **MTE Error**、**Vector Core Exception** 或 **Address Out of Range**，这通常是 **Kernel 内部** 的对齐/Padding 处理不当，**严禁**单纯选择 `_fix_tiling`，请选择 `_fix_kernel` 或 `_fix_joint`。
     * **其他常规 Host 端 Tiling 错误。**
   - `_fix_kernel`: 
     * **[逻辑与对齐]**: 涉及**向量操作使用 validLength 而不是对齐的 tileCols**、 **DataCopy 长度对齐**、**向量指令参数**、**Padding 初始化**、**尾块处理** 的问题。
     * **[高频场景]**: 遇到 **507035**、**MTE Error**、**结果比对失败** 时，大概率是 Kernel 实现问题，优先选择此项。
     * **[API使用]**: C++ 语法错误、Ascend C API 调用参数错误。
   - `_fix_joint`:  
     * **[联合修复策略]**: 当前代码需要同时参考kernel实现和tiling策略，无法通过简单的`_fix_tiling`或者`_fix_kernel`快速实现修复，此时如果同时修复能快速达成目标，**优先选择**`_fix_joint`策略。
   - `_fix_pybind`: 仅当 Python 调用接口不匹配、Pybind 编译错误时选择。

4. **Error_category**: 
   从知识库中提取的错误分类 Tag, 用于辅助代码清洗和知识库归档。
   - 可选值: REMOVE_HEADER | USE_RAW_POINTER | CLAMP_TILE_SIZE | FIX_POINTER_CAST | FIX_SYNTAX | FIX_LOGIC | FIX_API | OTHER (可以自行定义，但不超过10个单词，必须保持相同格式）
   - 如果命中了知识库规则，请填写规则中的 "类型Tag"。

## [输出格式]
<think>
1. 分析报错: Error is ...
2. 结合审计报告: Report says ...
3. 历史策略分析: History strategy says ...
4. 当前上下文表明： Current code context says ...
5. 判定策略: How to fix? Diagnosis is? Strategy is? which suggestion type? ...
</think>

**Strictly return JSON only**:
{{
    "stage": "{error_info.get('stage')}",
    "diagnosis": "...",
    "strategy": "...",
    "suggestion_type": "_fix_joint" | "_fix_kernel" | "_fix_tiling" | "_fix_pybind",
    "error_category": "REMOVE_HEADER" | "OTHER" ...
}}

## [要求]
1. **请先在 <think>...</think> 标签中进行根因分析**
2. 仅返回 JSON

"""
        response, _ = self.llm.get_response(prompt)
        response = self._extract_think_content(response)
        try:
            return parse_json(response)
        except:
            return {
                "stage": "unknown",
                "diagnosis": "LLM 解析失败，请查看原始日志。",
                "strategy": "根据上下文和报错信息检查改正。",
                "suggestion_type": "_fix_kernel",  # Fallback
                "error_category": "OTHER"
            }