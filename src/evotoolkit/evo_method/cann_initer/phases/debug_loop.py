"""
版本: debug_loop_v0.9.6 (“Planner (规划) -> Executor (执行) -> Auditor (审计/验收)” 的架构)
位置: evotoolkit/evo_method/cann_initer/phases/debug_loop.py

================================================================================
[已实现 - 核心架构重构]
1. 原子能力解耦 (Atomic Capabilities):
   将调试过程中的通用能力拆解为独立原子方法，供所有 Agent 复用：
   - _inject_logic_safeguard: 逻辑死锁/超时防御 (针对 FIX_LOGIC)。
   - _record_diagnosis_to_history: 统一的历史记录管理。
   - _save_debug_prompt: 统一的 Prompt 落盘机制 (支持重试计数)。
   - _apply_code_cleaning: 动态代码清洗 (去毒药头文件 + 去中文幻觉)。
   - _check_circuit_breaker: 差异化的熔断检测 (Kernel/Tiling/Pybind 不同阈值)。

2. 通用重试引擎 (Generic Retry Engine):
   实现了 _fix_with_retry 模板方法，统一了 Kernel、Tiling、Pybind 的修复流程。
   消除了不同 Agent 之间的实现不对称性。

3. use_analyzer=False,  # Analysis 已经在 dispatch 阶段完成了
    也即是目前 _fix_tiling pybind也接入 ErrorAnalyzer (即使use_analyzer=False)。
   -> 但后续还需在 analysis_agent 中增加针对 Tiling/Host 代码的诊断规则。

================================================================================
[已实现 - 关键特性增强]
1. In-Loop Retry (原地重试机制):
   当熔断机制触发（代码严重坍塌/截断）时，不再退出到外层编译循环，
   而是直接在内部生成严厉警告 Prompt 进行重试。
   -> 收益：避免了重新编译旧代码造成的几十秒算力浪费。

2. 逻辑死锁防御 (Anti-Deadlock):
   当 Analysis Agent 诊断出逻辑错误 (FIX_LOGIC) 时，自动注入防死循环/防越界提示。

3. 动态清洗与正则外科手术:
   基于专家建议 (suggestion_type)，精准剔除 Host 端头文件和标准库依赖。

4. 知识库 自动化分析
================================================================================
[已完成]
1.  在主动规划 planner 的完成，变成**基于 Plan 的状态机**
    保持全局 plan，原子修复，动态添加plan
2.  除了knowledge_base.json作为debug知识库，动态检索的RAG知识库嵌入有问题，待修复。

[v0.8 修复内容]
1. 新增 `_strict_loop_idx` 计数器，解决 Prompt 文件覆盖问题
2. 新增 `_total_compile_attempts` 全局编译计数器
3. 修改 `_save_debug_prompt` 使用三级编号: M{宏观}_S{严格}_T{重试}
4. 修改 `_dump_success_sample` 增加 strict_idx 避免覆盖
5. 保持原有架构不变，仅修复计数逻辑
"""
"""
evotoolkit/examples/cann_init/agent/
├── knowledge_base.json          <-- [核心] 你的最终知识库 (由 MD 转换 + Learner 自动追加)
├── output/
│   └── knowledge_candidates/    <-- [中间态] DebugLoop 甩出来的成功样本
├── _config.py
├── 8_iter_debug.py
├── 11_knowledge_learner.py
└── ...
"""
import time
from ..run_config import CANNIniterConfig
from .analysis_agent import ErrorAnalyzer
from evotoolkit.core import Solution
from typing import TYPE_CHECKING, Callable, Any
import json
import re
from ..parsers import parse_code, parse_json
from pathlib import Path
if TYPE_CHECKING:
    from ..run_config import CANNIniterConfig
    from ..run_state_dict import CANNIniterRunStateDict


class DebugLoop:
    """
    迭代调试循环 (v0.9.4)
    架构: Planner (宏观规划) + Executor (微观执行) + Auditor (验收)
    """

    def __init__(self, config: "CANNIniterConfig", run_state_dict: "CANNIniterRunStateDict"):
        self.config = config
        self.run_state_dict = run_state_dict
        self.analyzer = ErrorAnalyzer(config.running_llm, config.knowledge_base_path if hasattr(config, 'knowledge_base_path') else "knowledge_base.json")

        # 显式初始化 Analysis 存储
        self.run_state_dict.latest_analysis = None
        # [New] Plan 管理
        self.run_state_dict.plan = []
        self.run_state_dict.current_step_idx = 0
        self.run_state_dict.current_iteration = 0  # 宏观行动点数 (Macro Budget)

        if not hasattr(self.run_state_dict, 'debug_history'):
            self.run_state_dict.debug_history = []

        # 精细化计数器，解决 Prompt 覆盖问题
        self._strict_loop_idx = 0  # Strict Loop 内部编译尝试序号
        self._total_compile_attempts = 0  # 全局编译尝试计数 (用于调试统计)
        self._current_step_id = "init"  # 当前执行的 Step ID (用于文件名)

        # [v0.9 新增] Plan 反思相关
        self._consecutive_failures = 0  # 连续失败计数
        self._plan_revision_count = 0  # Plan 修正次数
        self._max_plan_revisions = 1  # 最多修正 1 次 Plan
        self._failure_history = []  # 失败历史记录 (用于反思)
        self._last_audit_failure_reason = None # 存储上次的审计失败原因
        self._current_step_retries = 0

        self._last_iteration_reflection_triggered = -1  # 上次因迭代数触发反思的迭代数

        # [v0.9 新增] 逃避模式检测关键词 (与 analysis_agent 保持一致)
        self._avoidance_keywords = [
            # if (dim > X) return
            r"if\s*\(\s*featureDim\s*>\s*\d+\s*\)\s*return",  # 精确匹配
            r"if\s*\(\s*totalCols\s*>\s*\d+\s*\)\s*return",
        ]

    def _verbose(self, msg: str):
        if self.config.verbose:
            print(msg)

    # =========================================================================
    # [v0.9.4 新增] 错误签名提取 - 用于识别"同一个错误"
    # =========================================================================
    def _get_error_signature(self, error_info: dict) -> str:
        """
        从错误信息中提取签名，用于判断是否是"同一个错误"
        
        签名策略：
        1. 优先使用错误码（如 507035）
        2. 其次使用阶段 + 错误类型关键词
        3. 保持简短，便于匹配
        """
        if error_info is None:
            return "unknown:none"

        stage = error_info.get('stage', 'unknown')
        error_str = str(error_info.get('error', ''))

        if stage == 'semantic_audit':
        # 直接使用 error 字段作为签名 (已经是格式化的)
            return error_str[:50] if error_str else "semantic:unknown"
        
        # 尝试提取错误码 (如 507035, EZ9999 等)
        error_code_match = re.search(r'\b(\d{5,6}|E[A-Z]\d{4})\b', error_str)
        if error_code_match:
            return f"{stage}:{error_code_match.group(1)}"
        
        # 尝试提取关键错误类型
        error_keywords = [
            "MTE write address out of range",
            "vector core exception",
            "compile error",
            "correctness failed",
            "timeout",
            "out of memory",
        ]
        for kw in error_keywords:
            if kw.lower() in error_str.lower():
                # 简化关键词作为签名
                short_kw = kw.split()[0:3]  # 取前3个词
                return f"{stage}:{'-'.join(short_kw)}"
        
        # 兜底：使用阶段
        return f"{stage}:unknown"


    def _get_failed_diagnoses_for_error(self, error_signature: str) -> list:
        """
        从 _failure_history 中提取针对同一错误签名的历史诊断
        
        用途：传给 analyzer.analyze()，让 LLM 知道哪些方向已经尝试过
        """
        failed_diagnoses = []
        for record in self._failure_history:
            # 检查是否是同一错误签名
            if record.get('error_signature') == error_signature:
                diag = record.get('diagnosis', '')
                if diag and diag not in failed_diagnoses:
                    failed_diagnoses.append(diag)
        return failed_diagnoses


    # =========================================================================
    # [主循环] State Machine Logic 基于 Plan 的状态机
    # =========================================================================
    def run(self, python_ref: str) -> dict:
        """
        混合模式主循环：
        1. 检查是否有 Plan，没有则生成。
        2. 获取当前 Step。
        3. 如果是 Semantic 模式 -> 执行并审计。  循环基于budget
        4. 如果是 Strict 模式 -> 进入旧版的 "Compile-Eval-Fix" 循环 (复用原有逻辑)。循环基于budget
        5. 增加 Plan 反思机制
        """

        # 0. 初始化 Plan
        if not self.run_state_dict.plan:
            print("\n" + "▓" * 60)
            print(" 🧩  [Phase 0] INITIAL PLANNING ")
            print("▓" * 60)
            full_context_str = self._build_full_context_string(self._get_full_context())
            new_plan = self.analyzer.generate_initial_plan(
                full_context_str,
                self.run_state_dict.op_name
            )
            # 保底逻辑
            # 检查生成结果
            if not new_plan:
                print("  [Warn] Planner failed to generate plan. Fallback to default Strict Mode.")
                new_plan = [{
                    "step_id": "fallback",
                    "goal": "Fix compilation and execution errors",
                    "agent": "_fix_kernel",  # 默认先修 Kernel
                    "mode": "strict",
                    "retry_budget": 5
                }]
            # 统一赋值并显示 Plan 类型
            for step in new_plan:
                if 'status' not in step: step['status'] = 'pending'
            self.run_state_dict.plan = new_plan
                
            # 显示 Plan 类型
            plan_type = "1 Step (Direct Strict)" if len(new_plan) == 1 else "2 Step (Semantic + Strict)"
            print(f"  [Planner] Plan Type: {plan_type}")
            print(f"  [Planner] Total Steps: {len(new_plan)}")
                
            self._print_plan()

        # 全局大循环 (宏观预算控制)
        # 这里的 max_debug_iterations 代表
        # 一轮“生成+修复”的大周期里，总共可以进行多少次决策动作（类似Planner 的行动点数（Action Points)
        while self.run_state_dict.current_iteration < self.config.max_debug_iterations:
            self.run_state_dict.current_iteration += 1
            iter_num = self.run_state_dict.current_iteration

            print(f"\n\n{'=' * 80}")
            print(f"  🔄  GLOBAL ITERATION {iter_num} / {self.config.max_debug_iterations}")
            print(f"{'=' * 80}")

            # 1. Plan 完成检查
            if self.run_state_dict.current_step_idx >= len(self.run_state_dict.plan):
                print("\n 🎉  [Debug] All planned steps completed! Final Verification...")
                return self._final_strict_check()

            # 2. 获取当前 Step
            current_step = self.run_state_dict.plan[self.run_state_dict.current_step_idx]
            
            # 如果当前步骤已被标记为完成（由子步骤搞定的），直接跳过
            if current_step.get('status') == 'completed':
                print(f"\n ⏭️  [Skip] Step {current_step['step_id']} already completed by substep.")
                self.run_state_dict.current_step_idx += 1
                continue

            if 'status' not in current_step:
                current_step['status'] = 'pending'
            self._current_step_id = str(current_step.get('step_id', 'unknown'))

            print(f"\n 📍  [Current Step Focus]")
            print(f"   ID:     {current_step['step_id']}")
            print(f"   Goal:   {current_step['goal']}")
            print(f"   Mode:   {current_step.get('mode')}")
            print(f"   Agent:  {current_step['agent']}")
            print(f"   Budget:  {current_step['retry_budget']}")
            print(f"   Status: {current_step.get('status', 'pending')}")
            print("-" * 40)

            # ----------------------------------------------------
            # 分支 A: 语义模式 (Semantic Mode) - 审计驱动
            # ----------------------------------------------------
            if current_step.get('mode') == 'semantic_only':
                print(f"\n 🚀  [Branch A] Entering SEMANTIC Mode (Auditor-Driven)")
                step_budget = int(current_step.get('retry_budget', 3))

                if current_step.get('status') == 'pending':
                    self._current_step_retries = 0  # 重置 step 级别的重试计数

                # [v0.9.3 修复] 内部重试循环
                while self._current_step_retries < step_budget:
                    self._current_step_retries += 1
                    retry_num = self._current_step_retries

                    print(f"\n   📌 [Semantic Retry {retry_num}/{step_budget}]")

                    # A1. 执行 (Blind Write)
                    if current_step.get('status') == 'pending' or retry_num > 1:
                        self._execute_step_action(current_step, last_failure_reason=self._last_audit_failure_reason)
                        current_step['status'] = 'auditing'
                        self._last_audit_failure_reason = None  # 重置

                    # [v0.9.6 移除] Parent Verification 逻辑已移除
                    # 因为 SubStep 现在继承父 Step 的 criteria，通过后直接标记父 Step 为 completed
                    # 不再需要 Parent Verification

                    # A2. 审计 (Auditor)
                    print(f"\n 🧐  [Auditor Verdict] (Retry {retry_num}/{step_budget})")
                    full_context_str = self._build_full_context_string(self._get_full_context())
                    audit_res = self.analyzer.audit_step(current_step, full_context_str, self._get_full_context())
                    
                    # 构造 semantic mode 的伪 error_info
                    semantic_error_info = {
                        "stage": "semantic_audit",
                        "error": f"step:{current_step['step_id']}:audit:{audit_res.get('status', 'unknown')}",
                        "goal": current_step.get('goal', '')[:100]
                    }
                    # 记录执行结果
                    self._record_execution_result(audit_res, current_step, error_info=semantic_error_info)

                    # 无论 Audit 结果如何，只要检测到 LLM 在逃避，立即触发反思(作为保底，虽然 run 方法里已经优先检查了)
                    if self._detected_avoidance_pattern(audit_res):
                        print(f" ⚠️  [Avoidance Detected] Detected evasion strategy! Triggering Immediate Reflection...")
                        # 强制触发反思
                        reflection_result = self._do_plan_reflection()
                        if reflection_result.get('should_revise_plan'):
                            self._apply_plan_revision(reflection_result)
                            break  # 跳出内部 retry 循环，让外部大循环加载新的 Plan

                    # [v0.9 新增] 检查是否是 PLAN_INVALID (元验收标准失败)
                    if audit_res.get('status') == 'PLAN_INVALID':
                        print(f" ⚠️  [Plan Invalid] {audit_res.get('reason')}")
                        if self._plan_revision_count < self._max_plan_revisions:
                            reflection_result = self._do_plan_reflection()
                            if reflection_result.get('should_revise_plan'):
                                self._apply_plan_revision(reflection_result)
                                break  # 跳出内部循环，让外部循环继续
                        else:
                            print(f" ⚠️  [Plan Revision Limit] 已达到最大修正次数")
                        break

                    # PASSED
                    elif audit_res['status'] == 'PASSED':
                        print(f" ✅  [Audit PASSED] Score: {audit_res.get('score', 0)}")
                        current_step['status'] = 'completed'
                        self.run_state_dict.current_step_idx += 1
                        self._consecutive_failures = 0
                        self._current_step_retries = 0  # 重置
                        self._last_audit_failure_reason = None

                        # [v0.9.6 新增] 如果当前是 SubStep，同时标记父 Step 为 completed
                        self._mark_parent_completed_if_substep(current_step)

                        break  # 成功，跳出内部循环

                    else:
                        print(f" ❌  [Audit FAILED] Reason: {audit_res.get('reason')}")
                        # 记录失败原因供下次重试使用
                        self._last_audit_failure_reason = audit_res.get('reason', '')[:600]  # 限制长度
                        self._consecutive_failures += 1

                        # [v0.9.3 修复] 只有在 budget 耗尽后才检查是否需要 Plan 反思
                        if self._current_step_retries >= step_budget:
                            print(f" ⏰  [Budget Exhausted] Step retry budget ({step_budget}) exhausted")
                            if self._should_reflect_on_plan(audit_res, iter_num):
                                reflection_result = self._do_plan_reflection()
                                if reflection_result.get('should_revise_plan'):
                                    self._apply_plan_revision(reflection_result)
                                    break
                            # Budget 耗尽且不需要反思，插入 Sub-step
                            self._insert_sub_step(current_step, audit_res.get('sub_step_suggestion', 'Retry fix'))
                            break

                        # Budget 未耗尽，继续内部重试
                        print(f"   ↻ Retrying... ({retry_num}/{step_budget})")
            # ----------------------------------------------------
            # 分支 B: 严格模式 (Strict Mode) - 编译器驱动 (旧版循环)
            # ----------------------------------------------------
            elif current_step.get('mode') == 'strict':  # mode == 'strict'
                print(f"\n 🔧  [Branch B] Entering STRICT Mode (Compile-Driven)")
                # 这里调用封装好的 Executor，给予它有限的 Budget
                # 这相当于把原来的 DebugLoop 作为一个子函数调用
                budget = int(current_step.get('retry_budget', 3))
                print(f"  [Executor] Entering Strict Loop (Budget: {budget})...")
                # 重置 step 级别计数器
                self._current_step_retries = 0

                result = self._run_bounded_strict_loop(budget)
                # 更新 step 级别计数器 (strict 模式下，整个 budget 视为一次尝试)
                self._current_step_retries = result.get('actual_attempts', budget)
                # [v0.9 新增] 记录执行结果
                self._record_execution_result(result, current_step, error_info=result.get('last_error_info'))

                if result['status'] == 'SUCCESS':
                    print(f" ✅  [Step Verified] Compilation Success!")
                    current_step['status'] = 'completed'
                    self.run_state_dict.current_step_idx += 1
                    self._consecutive_failures = 0  # [v0.9] 重置
                    self._current_step_retries = 0  # 重置

                    # 如果这是最后一步，直接返回成功
                    if self.run_state_dict.current_step_idx >= len(self.run_state_dict.plan):
                        return {"success": True, "code": self._assemble_code()}

                elif result['status'] == 'ESCALATED':

                    self._consecutive_failures += 1  # [v0.9] 增加
                    # [v0.9 新增] 检查是否需要 Plan 反思(budget 已在 _run_bounded_strict_loop 中耗尽)
                    if self._should_reflect_on_plan(result, iter_num):
                        reflection_result = self._do_plan_reflection()
                        if reflection_result.get('should_revise_plan'):
                            self._apply_plan_revision(reflection_result)
                            continue

                    # [关键] Executor 发现自己修不好，向上报错
                    # 简单处理：插入一个 Sub-step 尝试调整架构
                    feedback = result.get('feedback', 'Compile failed consistently')
                    print(f" ⚠️ [Escalation] Executor failed to fix within budget. Reason: {feedback}")
                    self._insert_sub_step(current_step, f"Fix persistent error: {feedback}")

                else:  # FAILED (Budget exhausted)
                    print(f" ❌  [Failed] Strict step failed. Retrying with sub-step...")
                    self._consecutive_failures += 1    # [v0.9] 增加
                    self._insert_sub_step(current_step, "Retry strict implementation with different approach")
            else:
                print("analysis_agent.py中的LLM回复出错，不是'semantic_only'或'strict'中的任意一种，请检查generate_initial_plan方法")
                break
        print("\n 🛑  [Debug] Global iteration budget exhausted.")
        return {"success": False, "code": self._assemble_code()}

    def _should_reflect_on_plan(self, result: dict, iteration: int) -> bool:
        """
        [v0.9 新增] 判断是否需要进行 Plan 反思
        触发条件:
        1. 当前 Step 的 retry_budget 已耗尽 (前提条件)
        2. 且满足以下任一:
           - 连续 n 次失败 （按照 budget累计 计数） 设置很大，先后不启用
           - 检测到"逃避模式" （run中的已有方法的保底）
           - 达到一定迭代数仍未解决（宏观） 
           - substeps 连续无法收敛 (详细见 _insert_sub_step 方法)
        """
        # 已经修正过太多次，不再反思
        if self._plan_revision_count >= self._max_plan_revisions:
            return False

        # [v0.9.3 新增] 获取当前 step 的 retry_budget
        current_step = None
        step_budget = 3
        if self.run_state_dict.current_step_idx < len(self.run_state_dict.plan):
            current_step = self.run_state_dict.plan[self.run_state_dict.current_step_idx]
            retry_budget = current_step.get('retry_budget')
            if retry_budget is not None:
                try:
                    step_budget = int(retry_budget)
                except (ValueError, TypeError):
                    print(f" [Warn] retry_budget 转换失败，使用默认值 3")
            else:
                print(f" [Warn] retry_budget 不存在，使用默认值 3")

        # [v0.9.3 核心改进] 只有当前 step 的重试次数达到 budget 后才考虑反思
        if self._current_step_retries < step_budget:
            return False

        # 条件1: 连续 n 次失败 (budget 计数)
        if self._consecutive_failures >= 999:
            self._verbose(f"🤔 [Reflection Trigger] 连续失败 {self._consecutive_failures} 次，触发 Plan 反思")
            return True

        # 条件2: 检测到逃避模式
        if self._detected_avoidance_pattern(result):
            self._verbose("🤔 [Reflection Trigger] 检测到逃避模式，触发 Plan 反思")
            return True

        # 条件3: 达到一定迭代数仍未解决，且当前 step 已耗尽预算（宏观）
        ITERATION_THRESHOLD = 5  # 每隔 5 次迭代才可能触发一次
        if iteration >= ITERATION_THRESHOLD and not result.get('success', False) and result.get('status') != 'PASSED':
            # 检查是否已经在这个"迭代区间"触发过了
            # 例如: 第5次触发后，下次需要到第10次才能再触发
            if iteration > self._last_iteration_reflection_triggered + ITERATION_THRESHOLD:
                self._verbose(f"🤔 [Reflection Trigger] 迭代 {iteration} 次仍未解决，触发 Plan 反思")
                self._last_iteration_reflection_triggered = iteration  # 记录本次触发的迭代数
                return True
            else:
                self._verbose(f"   [Skip] 迭代条件已在 iter={self._last_iteration_reflection_triggered} 触发过，跳过")

        return False

    def _detected_avoidance_pattern(self, result: dict) -> bool:
        """
        [v0.9 新增] 检测是否在"逃避问题"而非"解决问题"
        1. 只检查 strategy 和 sub_step_suggestion，不检查 reason (reason 通常是对问题的描述)
        2. 增加白名单过滤，避免技术术语误报（目前为空）
        """
        whitelist_patterns = [

        ]

        # 从 result 中提取可能包含逃避模式的文本
        texts_to_check = []

        # 检查诊断和策略
        if isinstance(result, dict):
            texts_to_check.append(str(result.get('strategy', '')))
            texts_to_check.append(str(result.get('sub_step_suggestion', '')))

        # 检查当前步骤的 goal
        if self.run_state_dict.current_step_idx < len(self.run_state_dict.plan):
            current_step = self.run_state_dict.plan[self.run_state_dict.current_step_idx]
            # 只检查子步骤的 goal，原始步骤的 goal 是规划阶段定的，不应该触发
            if "_fix" in str(current_step.get('step_id', '')):  # 这是动态插入的子步骤
                texts_to_check.append(str(current_step.get('goal', '')))

        # 合并文本进行检查
        combined_text = " ".join(texts_to_check)

        # 先检查白名单，如果命中白名单则跳过
        for wl_pattern in whitelist_patterns:
            if re.search(wl_pattern, combined_text, re.IGNORECASE):
                return False  # 白名单命中，不是逃避

        for keyword in self._avoidance_keywords:
            if re.search(keyword, combined_text, re.IGNORECASE):
                self._verbose(f"  ⚠️ 检测到逃避模式关键词: {keyword}")
                return True

        return False

    def _do_plan_reflection(self) -> dict:
        """
        [v0.9 新增] 执行 Plan 反思
        """
        self._verbose("🔄 [Plan Reflection] 开始反思当前 Plan...")

        # 收集失败模式
        failed_patterns = [r.get('diagnosis', '') for r in self._failure_history[-5:] if r.get('diagnosis')]

        # 调用 Analyzer 的反思方法
        reflection = self.analyzer.reflect_on_plan(
            current_plan=self.run_state_dict.plan,
            execution_history=self._failure_history,
            failed_patterns=failed_patterns,
            op_name=self.run_state_dict.op_name
        )

        self._verbose(f"🔄 [Plan Reflection] 反思结果: {reflection.get('reflection_reason', 'N/A')}")

        return reflection

    def _apply_plan_revision(self, reflection_result: dict):
        """
        [v0.9 新增] 应用 Plan 修正
        """
        revised_plan = reflection_result.get('revised_plan', [])
        if not isinstance(revised_plan, list) or len(revised_plan) == 0:
            self._verbose("⚠️ [Plan Revision] 修正后的 Plan 无效（空或非列表），保持原 Plan")
            return

        # [新增] 验证每个步骤的基本结构
        for step in revised_plan:
            if not isinstance(step, dict) or 'step_id' not in step:
                self._verbose("⚠️ [Plan Revision] 步骤结构不完整，保持原 Plan")
                return
            # 注入 status
            if 'status' not in step:
                step['status'] = 'pending'
            # 注入 budget
            if 'retry_budget' not in step:
                step['retry_budget'] = 3 if step.get('mode') == 'semantic_only' else 5

        self._verbose("✨ [Plan Revision] 应用修正后的 Plan")
        self._verbose(f"   修正原因: {reflection_result.get('reflection_reason', 'N/A')}")

        # 替换 Plan
        self.run_state_dict.plan = revised_plan
        self.run_state_dict.current_step_idx = 0  # 重置步骤索引
        self._plan_revision_count += 1
        self._last_iteration_reflection_triggered = -1
        # 重置状态
        self._consecutive_failures = 0

        # 打印新 Plan
        self._print_plan()

    def _record_execution_result(self, result: dict, step: dict, error_info: dict = None):
        """
        [v0.9 新增] 记录执行结果用于反思
        """
        if not isinstance(result, dict):
            result = {"status": "unknown", "raw": str(result)}

        record = {
            "macro_iteration": self.run_state_dict.current_iteration,
            "strict_loop_idx": self._strict_loop_idx,
            "step_id": step.get('step_id', 'unknown'),
            "goal": str(step.get('goal', ''))[:500],
            "success": result.get('success', False) or result.get('status') == 'PASSED',
            "diagnosis": str(result.get('diagnosis', result.get('reason', '')))[:700],
            "strategy": str(result.get('strategy', result.get('sub_step_suggestion', '')))[:700],
            "status": result.get('status', 'unknown'),
            "error_signature": self._get_error_signature(error_info) if error_info else "unknown",
        }
        self._failure_history.append(record)

        # 保持历史记录在合理范围内
        if len(self._failure_history) > 20:
            self._failure_history = self._failure_history[-20:]
    # =========================================================================
    # [Executor] Strict Loop (微观执行: 原 DebugLoop 逻辑的封装)
    # =========================================================================
    def _run_bounded_strict_loop(self, budget: int) -> dict:
        """
        运行旧版的 "Compile -> Evaluate -> Dispatch Fix" 循环。
        但受到 budget 限制。
        返回: {'status': 'SUCCESS'|'ESCALATED', 'feedback': ...}
        在循环中更新 _strict_loop_idx
        """
        last_error_info = None
        last_analysis_result = None
        last_stage = "startup"
        actual_attempts = 0

        # 定义阶段优劣等级 (Success > Correctness > Deploy > Compile > Startup)
        stage_rank = {
            "startup": 0, "unknown": 0,
            "compile": 1,
            "deploy": 2,
            "correctness": 3,
            "success": 4
        }
        for i in range(budget):
            actual_attempts = i + 1
            self._strict_loop_idx = i
            self._total_compile_attempts += 1

            print(f"    -> [Debug] [Strict Attempt {i + 1}/{budget}] "
                  f"(Macro Iter: {self.run_state_dict.current_iteration}, "
                  f"Total Compiles: {self._total_compile_attempts})")
            if i == 0:
                print("[Debug] Strict Attempt 开始。若 i=0 则是本 Step 第一次编译")

            # ... Solution 构建与 evaluate ...
            # 1. 组装当前代码并评估(Compile & Run & Evaluate)
            kernel_src = self.run_state_dict.kernel_src
            other_info = {
                "host_tiling_src": self.run_state_dict.tiling_src,
                "host_operator_src": self.run_state_dict.operator_src,
                "python_bind_src": self.run_state_dict.pybind_src,
                "save_compile_to": None
            }
            solution = Solution(sol_string=kernel_src, other_info=other_info)
            result = self.config.task.evaluate_solution(solution)

            # 获取当前错误信息 (如果是 Success，error_info 为空或无关)
            current_error_info = result.additional_info or {}
            current_stage = "success" if result.valid else current_error_info.get("stage", "unknown")

            # 2. [知识捕获核心逻辑] Auto-Learn 检查上一轮的策略是否有效
            # 我们在 Iter N，检查的是 Iter N-1 的 Analysis 是否让 Stage 提升了
            prev_analysis = self.run_state_dict.latest_analysis  # 获取上一轮产生的分析
            if i > 0 and prev_analysis and last_error_info:
                curr_rank = stage_rank.get(current_stage, 0)
                last_rank = stage_rank.get(last_stage, 0)
                # 判定条件: 检测阶段跃迁，捕获成功经验 (例如 compile -> correctness)
                if curr_rank > last_rank:
                    print(f"  [Auto-Learn] Detected progress: {last_stage} -> {current_stage}")
                    print(f"  [Auto-Learn] The strategy from Iter {i} worked. Dumping candidate...")
                    self._dump_success_sample(
                        iter_num=self.run_state_dict.current_iteration,  # 这里的 iter 是指“当前通过验证的这一轮”
                        strict_idx=i,
                        error_info=last_error_info,  # 上一轮的错误 (是它触发了分析)
                        analysis=prev_analysis,  # 上一轮的分析 (是它解决了错误)
                        prev_stage=last_stage,
                        curr_stage=current_stage
                    )
            # 3. Success Check 成功退出检查
            if result.valid:
                self._verbose("[Debug] SUCCESS!")
                return {
                    'status': 'SUCCESS',
                    'actual_attempts': actual_attempts,  
                    'last_error_info': last_error_info,  
                }

            # 4. Dispatch Fix 失败处理
            self._verbose(f"[Debug] Failed at Stage: {current_stage}")
            # 错误打印
            print("\n" + "-" * 60)
            print(f"[DEBUG DUMP] Iteration {i + 1} Failed")
            save = False
            self._dump_raw_error(current_error_info, self.run_state_dict.current_iteration, save)
            print("-" * 60 + "\n")

            # 5. [新增] 动态分发修复任务 (Smart Dispatch)
            # 传入 prev_analysis 是为了预防逻辑死循环，但分发主要依赖新一轮的分析
            # 在这里不直接 _classify_error，而是交给 _dispatch_fix 内部去先分析再分发
            self._dispatch_fix(current_error_info)

            # 记录本轮分析结果到 failure_history
            if self.run_state_dict.latest_analysis:
                current_step = self.run_state_dict.plan[self.run_state_dict.current_step_idx] \
                    if self.run_state_dict.current_step_idx < len(self.run_state_dict.plan) \
                    else {"step_id": "strict_loop", "goal": "Fix error"}
                self._record_execution_result(
                    result=self.run_state_dict.latest_analysis,
                    step=current_step,
                    error_info=current_error_info  # 传入真实 error_info
                )

            # 6. 更新状态指针 (为下一轮做准备)
            last_error_info = current_error_info  # 当前错误变成下一轮的“历史错误”
            last_stage = current_stage

        return {
            'status': 'ESCALATED',
            'feedback': last_error_info.get('error', 'Unknown Error')[:100] if last_error_info else 'Unknown',
            'actual_attempts': actual_attempts,
            'last_error_info': last_error_info,
            'diagnosis': self.run_state_dict.latest_analysis.get('diagnosis', '') if self.run_state_dict.latest_analysis else '',
            'strategy': self.run_state_dict.latest_analysis.get('strategy', '') if self.run_state_dict.latest_analysis else '',
        }   

    # =========================================================================
    # [Plan Helpers] 执行与动态调整
    # =========================================================================

    def _execute_step_action(self, step, last_failure_reason=None):
        """执行 Plan 中的一步 (Goal-Driven Fix)"""
        agent = step.get('agent')
        print(f"\n ⚡  [Executor] executing atomic action: {agent}")
        goal = step.get('goal')
        print(f" 🎯  Goal: {step['goal']}")
        if last_failure_reason:
            # 限制长度，防止 Prompt 爆炸或过分干扰
            clean_reason = last_failure_reason[:800] + "..." if len(last_failure_reason) > 800 else last_failure_reason
            enhanced_goal = f"{goal}\n\n[上次审计失败原因 - 请重点关注]\n{clean_reason}"
        else:
            enhanced_goal = goal


        # 将 Step 的目标包装成 context 或 kwargs 传给 Fixer
        # 伪造一个 error_info 把 Goal 传进去
        dummy_error = {"stage": "plan_execution", "error": f"[Planning Goal]: {enhanced_goal}", "details": "This is a planned implementation step, not a runtime error. Please focus on achieving the goal."}
        step_kwargs = {"step_info": step} # 透传给 debug.py

        if agent == "_fix_joint":
            self._fix_joint(dummy_error, self._get_full_context(), pre_analysis=None, **step_kwargs)
        elif agent == "_fix_kernel":
            self._fix_kernel(dummy_error, self._get_full_context(), pre_analysis=None, **step_kwargs)
        elif agent == "_fix_tiling":
             self._fix_tiling(dummy_error, self._get_full_context(), pre_analysis=None, **step_kwargs)
        else:
            print(f"  [Warn] Unknown agent {agent}, skipping.")

    def _insert_sub_step(self, parent_step, suggestion):
        """
        动态插入子步骤 (Re-planning)---------支持 _fix 后缀命名
        SubStep 继承父 Step 的 acceptance_criteria
        如果在执行 Sub_Step 时又发现了问题，再次调用 _insert_sub_step。
        新子步骤 Sub_Sub_Step 会再次插入到当前执行位置。
        Plan 变为 [Step A, Sub_Sub_Step, Sub_Step, Step B]。
        下一轮循环会优先处理最新的 Sub_Sub_Step。
        一种 LIFO (后进先出) 的问题解决栈，适合 Debug 场景（先解决前置依赖）
        """
        # 1. 确定 Base ID (例如: "2.1")
        # 找到已有的同父 SubStep 数量，从 1 开始计数
        MAX_SUBSTEP_DEPTH = 2  # 最多 2 层子步骤
        parent_id = str(parent_step['step_id'])

        # 检查 SubStep 深度
        depth = parent_id.count('.')
        if depth >= MAX_SUBSTEP_DEPTH:
            print(f" ⚠️ [Planner] SubStep depth limit reached ({depth} >= {MAX_SUBSTEP_DEPTH})")
            print(f"    └─ Triggering Plan Reflection instead of inserting deeper SubStep")
            
            if self._plan_revision_count >= self._max_plan_revisions:
                print(f" ⚠️ [Planner] Cannot reflect: revision limit already reached")
                print(f"    └─ Forcing emergency fallback without incrementing revision count")
                # 不增加 revision_count，直接进入紧急模式
                self._force_emergency_fallback(parent_step, suggestion)
                return

            # 触发 Plan Reflection
            reflection_result = self._do_plan_reflection()
            if reflection_result.get('should_revise_plan'):
                self._apply_plan_revision(reflection_result)
            else:
                # 如果 LLM 拒绝反思，代码必须强制接管，防止空转
                print(f" ⚠️ [Planner] Reflection refused revision, but execution is stuck.")
                print(f"    └─ Forcing Emergency Plan Reset. ➕ Revision_count + 1")
                
                # 方案 A: 强制重置当前步骤状态，并增加预算 (原地复活)
                # 优点: 简单；缺点: 可能再次陷入死循环
                # parent_step['status'] = 'pending'
                # parent_step['retry_budget'] = int(parent_step.get('retry_budget', 3)) + 2
                
                # 方案 B : 强制生成一个兜底的"紧急修复" Plan
                # 优点: 彻底打断当前路径
                emergency_plan = [{
                    "step_id": "1",
                    "goal": f"Emergency fix due to recursive failures in {parent_id}. Focus on: {suggestion}",
                    "agent": "_fix_kernel" if parent_step['agent'] != '_fix_tiling' else '_fix_tiling',
                    "mode": "strict",
                    "retry_budget": 5,
                    "acceptance_criteria": [
                    "代码必须通过编译，无语法错误",
                    "向量操作（Neg、Exp、Adds、Reciprocal、Mul）规范"
                    ],
                    "status": "pending"
                }]
                self.run_state_dict.plan = emergency_plan
                self.run_state_dict.current_step_idx = 0
                self._consecutive_failures = 0
                self._current_step_retries = 0
                self._current_step_id = None  # 重置当前步骤 ID
                self._last_audit_failure_reason = None  # 清理失败原因
                self._plan_revision_count += 1
                self._print_plan() # 打印新计划
                
            return  # 退出，不再插入子步骤

        MAX_SUBSTEPS_PER_PARENT = 3
        existing_substeps = [
            s for s in self.run_state_dict.plan 
            if str(s.get('step_id', '')).startswith(f"{parent_id}.")
        ]

        if len(existing_substeps) >= MAX_SUBSTEPS_PER_PARENT:
            print(f" ⚠️ [Planner] Too many substeps for parent {parent_id} ({len(existing_substeps)} >= {MAX_SUBSTEPS_PER_PARENT})")
            print(f"    └─ Triggering Plan Reflection instead")
            
            if self._plan_revision_count < self._max_plan_revisions:
                reflection_result = self._do_plan_reflection()
                if reflection_result.get('should_revise_plan'):
                    self._apply_plan_revision(reflection_result)
                    return
            else:
                print(f"    └─ Revision limit reached, skipping substep insertion")
                return

        sub_idx = len(existing_substeps) + 1  # 从 1 开始
        new_id = f"{parent_id}.{sub_idx}"

        # 2. 扫描现有的 Plan，防止 ID 冲突
        # 如果 "2.1" 已经存在（说明之前插过一次且执行完了），则变为 "2.1.1"
        # 如果 "2.1.1" 也存在，则变为 "2.1.1.1"
        existing_ids = set(str(step['step_id']) for step in self.run_state_dict.plan)
        while new_id in existing_ids:
            sub_idx += 1
            new_id = f"{parent_id}.{sub_idx}"

        # 2. [v0.9.6 关键] 继承父 Step 的 acceptance_criteria
        # 这样 SubStep 通过后，父 Step 也一定能通过
        inherited_criteria = parent_step.get('acceptance_criteria', []).copy()
    
        # 可以在 criteria 开头添加本次修复建议作为额外提示
        if suggestion and suggestion not in inherited_criteria:
            inherited_criteria.insert(0, f"[Focus] {suggestion}")

        # 3. 构建子步骤
        sub_step = {
            "step_id": new_id,
            "goal": f"[SubStep] {suggestion}",
            "agent": parent_step['agent'],
            "mode": parent_step['mode'],
            "retry_budget": 3,
            "acceptance_criteria": inherited_criteria,  # [关键] 继承父 Step 的 criteria
            "_parent_step_id": parent_id,  # [新增] 记录父 Step ID，用于后续标记
            "status": "pending"
        }

        # 4. 子步骤会插在当前位置，下一轮会先执行这个子步骤
        self.run_state_dict.plan.insert(self.run_state_dict.current_step_idx, sub_step)
        print(f" ⚠️[Planner] Inserted Sub-step {new_id}: {suggestion}")
        print(f"    └─ Inheriting {len(inherited_criteria)} criteria from parent step {parent_id}")

    def _force_emergency_fallback(self, parent_step, suggestion):
        """
        紧急回退: 当 revision_count 已达上限但仍需处理时调用
        不增加 revision_count，直接重置到一个简单的 strict 模式
        """
        print(f" 🚨 [Emergency Fallback] Resetting to minimal strict plan (no revision count increment)")
        
        emergency_plan = [{
            "step_id": "emergency_1",
            "goal": f"[Emergency] Final attempt: {suggestion[:200]}",
            "agent": "_fix_kernel",
            "mode": "strict",
            "retry_budget": 3,  # 较小的预算，快速失败
            "acceptance_criteria": ["代码必须通过编译"],
            "status": "pending"
        }]
        
        self.run_state_dict.plan = emergency_plan
        self.run_state_dict.current_step_idx = 0
        self._consecutive_failures = 0
        self._current_step_retries = 0
        self._current_step_id = None
        self._last_audit_failure_reason = None
        # 注意: 不增加 _plan_revision_count
        
        self._print_plan()

    def _mark_parent_completed_if_substep(self, completed_step):
        """
        [v0.10.1 新增] 如果完成的是 SubStep，同时标记其父 Step 为 completed
    
        原理：SubStep 继承了父 Step 的 acceptance_criteria，
        SubStep 通过意味着父 Step 的 criteria 也已满足，
        因此可以直接跳过父 Step，避免重复审计。
        """
        parent_id = completed_step.get('_parent_step_id')
        if not parent_id:
            return  # 不是 SubStep
    
        # 查找父 Step 并标记为 completed
        for step in self.run_state_dict.plan:
            if str(step.get('step_id')) == str(parent_id):
                if step.get('status') != 'completed':
                    step['status'] = 'completed'
                    print(f" ✅  [Auto-Complete] Parent step {parent_id} marked as completed (SubStep passed)")
                break

    def _final_strict_check(self):
        """最后跑一次完整测试"""
        other_info = {
            "host_tiling_src": self.run_state_dict.tiling_src,
            "host_operator_src": self.run_state_dict.operator_src,
            "python_bind_src": self.run_state_dict.pybind_src
        }
        sol = Solution(sol_string=self.run_state_dict.kernel_src, other_info=other_info)
        res = self.config.task.evaluate_solution(sol)
        return {"success": res.valid, "code": self._assemble_code()}

    def _print_plan(self):
        print(" Global Debug Plan ")
        for s in self.run_state_dict.plan:
            print(f" [{s['step_id']}] {s['goal']} ({s.get('mode')})")

        if not self.run_state_dict.plan:
            print("  [Warn] Plan is empty!")
            return

        for i, step in enumerate(self.run_state_dict.plan):
            # 使用 json dump 格式化打印，ensure_ascii=False 保证中文正常显示
            step_str = json.dumps(step, indent=4, ensure_ascii=False)
            print(f"\n🔹 [Step {i + 1} | ID: {step.get('step_id')}]")
            print("-" * 40)
            print(step_str)

        print("\n" + "█" * 60 + "\n")

    # =========================================================================
    # [保留] 核心工具与旧版 Fixer (RAG, Dump, Context, etc.)
    # =========================================================================
    def _assemble_code(self) -> dict:
        return {
            "kernel_src": self.run_state_dict.kernel_src,
            "host_tiling_src": self.run_state_dict.tiling_src,
            "host_operator_src": self.run_state_dict.operator_src,
            "python_bind_src": self.run_state_dict.pybind_src,
        }

    def _get_full_context(self) -> dict:
        return {
            "kernel_src": self.run_state_dict.kernel_src,
            "tiling_src": self.run_state_dict.tiling_src,
            "operator_src": self.run_state_dict.operator_src,
            "pybind_src": self.run_state_dict.pybind_src,
        }

    def _classify_error_legacy(self, error_info: dict) -> str:
        """(Legacy) 基于规则的错误分类，作为 Analysis 失败时的保底"""
        stage = error_info.get("stage", "")
        error_msg = str(error_info.get("error", ""))
        if stage == "compile":
            if "kernel" in error_msg.lower() or ".cpp" in error_msg:
                return "_fix_kernel"
            elif "tiling" in error_msg.lower() or "host" in error_msg.lower():
                return "_fix_tiling"
            elif "pybind" in error_msg.lower():
                return "_fix_pybind"
        elif stage == "correctness":
            return "_fix_kernel"
        elif stage == "deploy":
            return "_fix_pybind"
        return "_fix_kernel"

    def _build_full_context_string(self, context: dict) -> str:
        """构建包含 Kernel 和 Host 代码的全量上下文，供分析 Agent 使用"""
        full_code = ""
        # 1. Kernel 代码 (核心)
        if context.get("kernel_src"):
            full_code += f"\n=== [Device Code] op_kernel.cpp ===\n{context['kernel_src']}\n"
        # 2. Host Operator 代码 (Tiling 实现)
        # [CRITICAL] 这是 Analysis Agent 之前看不到的“死角”
        if context.get("operator_src"):
            full_code += f"\n=== [Host Code] op_host.cpp ===\n{context['operator_src']}\n"
        # 3. Host Tiling Header (结构体定义)
        if context.get("tiling_src"):
            full_code += f"\n=== [Host Code] tiling.h ===\n{context['tiling_src']}\n"
        # 4. Pybind 接口代码
        # 这对于解决 "AttributeError", "RuntimeError: function not found" 至关重要
        if context.get("pybind_src"):
            full_code += f"\n=== [Interface Code] pybind_src.cpp ===\n{context['pybind_src']}\n"
        return full_code


    # =========================================================================
    # [新增] 通用原子能力 (Atomic Capabilities)  Knowledge Dumping & Logic Safeguard
    # =========================================================================

    def _retrieve_rag_context(self, error_info: dict, analysis_result: dict, agent_type: str) -> dict:
        """
        [RAG 核心] 基于报错和诊断，检索 API 文档和相似算子案例
        Returns:
            {
                "api_docs": str,      # API 文档字符串
                "ref_code": str       # 参考算子代码 (Kernel/Host)
            }
        """
        rag_data = {
            "api_docs": "",
            "ref_code": "",
            "is_hit": False  # 增加一个标志位
        }

        # 1. 检查知识库是否可用
        if not hasattr(self.config, 'knowledge_base') or not self.config.knowledge_base:
            return rag_data

        kb = self.config.knowledge_base

        # =========================================================
        # Part A: API 文档检索 (针对编译错误/API 误用)
        # =========================================================
        keywords = set()

        # A1. 从报错信息提取 (针对 "call to 'ReduceMax'" 这种模式)
        error_msg = str(error_info.get("error", ""))
        # 匹配单引号中的 C++ 符号，通常是函数名
        matches = re.findall(r"call to '([^']+)'", error_msg)
        for m in matches:
            # 提取函数名 (去除 namespace:: 和 <template>)
            clean_name = m.split('::')[-1].split('<')[0].strip()
            if len(clean_name) > 3 and clean_name[0].isupper(): # 简单过滤
                keywords.add(clean_name)

        # A2. [新增] 诊断关键词 -> API 类别映射 (Intent Mapping)
        # 利用 KnowledgeBase 已经做好的 api_categories
        intent_map = {
            "vec_reduce": ["reduce", "reduction", "sum", "max", "min", "softmax", "layernorm"],
            "data_copy": ["copy", "mte", "move", "ub", "gm", "alignment", "padding"],
            "vec_binary": ["add", "sub", "mul", "div", "binary"],
            "vec_unary": ["exp", "log", "abs", "cast", "convert"],
            "sync": ["sync", "barrier", "flag", "queue", "pipe", "deadlock"],
            "system": ["tiling", "block", "core"]
        }

        # 分析诊断文本
        diagnosis_text = ""
        if analysis_result:
            diagnosis_text = (analysis_result.get("diagnosis", "") + " " + 
                            analysis_result.get("strategy", "")).lower()
        
        # 加上报错信息摘要
        diagnosis_text += " " + error_msg[:200].lower()

        target_categories = set()
        for category, triggers in intent_map.items():
            for trigger in triggers:
                if trigger in diagnosis_text:
                    target_categories.add(category)
                    # 如果匹配到高优先级关键词，可以break inner loop
                    break

        # A3. [增强] 从知识库拉取整个类别的 API (Top N)
        # 这是一个巨大的改进：不仅仅搜"ReduceMax"，而是把 "ReduceMin", "ReduceSum" 一起拉出来
        api_candidates_from_category = []
        if hasattr(kb, 'index') and 'api_categories' in kb.index:
            for cat in target_categories:
                # 获取该类别下的所有 API
                apis_in_cat = kb.index['api_categories'].get(cat, [])
                # 限制每个类别只取前 5-8 个常用 API，防止 Context 爆炸
                # (knowledge_base.py 里的 scan 顺序通常是文件顺序，比较随机，可以考虑硬编码一些高频 API 优先)
                api_candidates_from_category.extend(apis_in_cat[:8]) 

        # 将类别检索到的 API 加入关键词集合 (作为补充)
        for api in api_candidates_from_category:
            keywords.add(api)

        # A4. [原有] 从诊断文本提取大写单词 (保底)
        # 只有当上面没匹配到分类时，才启用这个模糊猜测，避免噪音
        if not target_categories and analysis_result:
            text = analysis_result.get("diagnosis", "") + " " + analysis_result.get("strategy", "")
            candidates = re.findall(r'\b[A-Z][a-zA-Z0-9_]{3,}\b', text)
            stop_words = {"Kernel", "Tiling", "Host", "Device", "Error", "Fail", "Fix", "Ascend"}
            for w in candidates:
                if w not in stop_words:
                    keywords.add(w)

        # A5. 执行检索与文档生成
        api_lines = []
        # 对关键词排序，保证确定性；限制总数
        final_search_list = sorted(list(keywords))[:10] 
        
        processed_apis = set()

        for kw in final_search_list:
            res = kb.search_api(kw)
            if res['status'] == 'found':
                info = res['api_info']
                if info['name'] not in processed_apis:
                    desc = info.get('description', '').replace('\n', ' ')
                    # 简化输出格式
                    api_lines.append(f"- **{info['name']}**: {desc[:150]}...") 
                    processed_apis.add(info['name'])
            elif res['status'] == 'ambiguous':
                # 如果是模糊匹配，把候选者也列出来
                for cand in res.get('candidates', [])[:3]: # 只取前3个候选
                    # 这里可以递归调用 search_api 获取详情，或者只列名字
                    if cand not in processed_apis:
                        api_lines.append(f"- {cand} (Related to '{kw}')")
                        processed_apis.add(cand)

        if api_lines:
            # rag_data["api_docs"] = "\n".join(api_lines)
            # print(f"  [RAG] Retrieved {len(api_lines)} API docs based on intent: {list(target_categories)}")

            print(f"  [RAG] Retrieved {len(api_lines)} However 现在不使用，重置为空字符串")
            rag_data["api_docs"] = "\n"
            

        # =========================================================
        # Part B: 参考算子检索 (针对逻辑/架构问题)
        # =========================================================
        # 尝试获取当前算子名称
        op_name = "unknown"
        try:
            task = self.config.task
            # 增强兼容性：检查多层可能的属性
            if isinstance(getattr(task, "data", None), dict):
                op_name = task.data.get("op_name", "unknown")
            elif isinstance(getattr(task, "_data", None), dict):
                op_name = task._data.get("op_name", "unknown")
            elif isinstance(getattr(task, "input_data", None), dict):
                op_name = task.input_data.get("op_name", "unknown")
            # [新增] 直接从 run_state_dict 获取 (最稳妥)
            elif self.run_state_dict.op_name:
                op_name = self.run_state_dict.op_name
        except Exception as e:
            print(f"  [Warn] Failed to extract op_name: {e}")

        if op_name and op_name != "unknown":
            print(f"  [RAG] Searching for operator: {op_name}")
            # [增强 1] 多策略搜索列表
            # 搜索最相似的算子
            # 如果能搜到同名算子 (e.g. Softmax)，那就是标准答案参考
            # 如果搜不到，可能会搜到相似的 (e.g. Softplus)
            # 1. 原始名称 (SoftmaxCustom)
            # 2. 去除 Custom/V2 后缀 (Softmax)
            # 3. 转小写 (softmax)
            search_candidates = [op_name]

            # 简单的名称清洗逻辑
            clean_name = op_name.replace("Custom", "").replace("V2", "").replace("v2", "")
            if clean_name != op_name:
                search_candidates.append(clean_name)
            search_candidates.append(clean_name.lower())

            primary = None
            for candidate in search_candidates:
                res = kb.search_operator(candidate, top_k=1)
                if res.get("primary"):
                    primary = res.get("primary")
                    print(f"  [RAG] Hit reference operator: {primary['name']} (Query: {candidate})")
                    break

            if primary:
                rag_data["is_hit"] = True
                print(f"  [RAG] Found reference operator: {primary['name']} (Confidence: {res['confidence']})")

                # 根据当前正在修复的 Agent 类型，返回对应的参考代码
                if agent_type == "joint":
                    raw_host = primary.get('host_code')
                    raw_kernel = primary.get('kernel_code')

                    # 强制处理 None：如果内容存在则切片，不存在则使用指定提示语
                    host_c_str = raw_host[:3500] if raw_host else "None： 检索到为空"
                    kernel_c_str = raw_kernel[:3500] if raw_kernel else "None： 检索到为空"

                    rag_data["ref_code"] = (
                        f"// Reference Host Code\n{host_c_str}\n"
                        f"// Reference Kernel Code\n{kernel_c_str}"
                    )
                elif agent_type == "kernel":
                    # 对 kernel 分支也做同样的保护
                    raw_kernel = primary.get("kernel_code")
                    k_code = raw_kernel[:5000] if raw_kernel else "None： 检索到为空"
                    rag_data["ref_code"] = f"// Reference: {primary['name']} Kernel\n" + k_code
                elif agent_type == "tiling":
                    # 对 tiling 分支也做同样的保护
                    raw_host = primary.get("host_code")
                    h_code = raw_host[:5000] if raw_host else "None： 检索到为空"
                    rag_data["ref_code"] = f"// Reference: {primary['name']} Host Tiling\n" + h_code
        else: print("无法获取op_name")

        return rag_data

    def _load_one_shot_example(self, filename="tiling_each_row.md"):
        """加载 One-Shot 示例文件"""
        import os
        # 假设 examples 文件夹在当前文件的同级目录下
        # 如果你的文件结构不同，请调整这里的路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        example_path = os.path.join(current_dir, "examples", filename)

        try:
            if os.path.exists(example_path):
                with open(example_path, 'r', encoding='utf-8') as f:
                    return f.read()
            else:
                print(f"[Warn] One-Shot example not found: {example_path}")
                return None
        except Exception as e:
            print(f"[Error] Failed to load example: {e}")
            return None


    def _dump_success_sample(self, iter_num, strict_idx, error_info, analysis, prev_stage, curr_stage):
        """
        [知识库原始文件] 生成供知识库学习的样本文件 (JSON Schema 对齐 KnowledgeLearner)
        文件名格式: success_sample_{op}_{M宏观}_{S严格}_{from}_to_{to}_{timestamp}.json
        """
        if not analysis:
            return

        # 获取算子名称
        # 从 task 配置中提取 op_name，如果取不到则默认为 "unknown"
        op_name = "unknown"
        task = self.config.task
        try:
            # 尝试多种常见的属性名，防止 crash
            if hasattr(task, "data") and isinstance(task.data, dict):
                op_name = task.data.get("op_name", "unknown")
            elif hasattr(task, "_data") and isinstance(task._data, dict):
                op_name = task._data.get("op_name", "unknown")
            elif hasattr(task, "input_data") and isinstance(task.input_data, dict):
                op_name = task.input_data.get("op_name", "unknown")
            elif self.run_state_dict.op_name:
                op_name = self.run_state_dict.op_name
        except Exception as e:
            print(f"  [Warn] Failed to extract op_name: {e}")
            op_name = "unknown"

        # [Fixed] 我们将两个关键信息都保存下来
        action_decision = analysis.get("suggestion_type", "unknown")  # e.g., _fix_kernel
        rule_category = analysis.get("error_category", "OTHER")  # e.g., FIX_LOGIC

        sample_data = {
            "meta": {
                "macro_iteration": iter_num,      # 宏观行动点数
                "strict_loop_idx": strict_idx,    # [v0.8] Strict Loop 内序号
                "total_compile_attempts": self._total_compile_attempts,  # [v0.8] 全局编译计数
                "step_id": self._current_step_id, # [v0.8] 当前 Step ID
                "timestamp": time.strftime('%Y-%m-%d %H:%M:%S'),
                "fix_agent": action_decision
            },
            "prev_stage": prev_stage,
            "curr_stage": curr_stage,
            "raw_error": error_info,
            "effective_diagnosis": analysis.get("diagnosis", "N/A"),
            "effective_strategy": analysis.get("strategy", "N/A"),

            # [关键修改] 透传两个字段
            "action_decision": action_decision,  # 方法名
            "error_category": rule_category,  # 分类标签

            "kernel_code": self.run_state_dict.kernel_src,
            "host_code": self.run_state_dict.operator_src,
            "tiling_code": self.run_state_dict.tiling_src,
            "pybind_code": self.run_state_dict.pybind_src
        }

        # [v0.8 修复] 文件名包含 strict_idx，避免覆盖
        base_dir = Path(self.config.output_path).parent / "knowledge_candidates"
        base_dir.mkdir(parents=True, exist_ok=True)
        timestamp = int(time.time())
        # 新文件名格式: M{宏观}_S{严格}
        filename = f"success_sample_{op_name}_M{iter_num}_S{strict_idx}_{prev_stage}_to_{curr_stage}_{timestamp}.json"

        with open(base_dir / filename, "w", encoding="utf-8") as f:
            json.dump(sample_data, f, indent=2, ensure_ascii=False)
        print(f"  [Auto-Learn] Sample saved to {filename}")

    def _inject_logic_safeguard(self, analysis_result: dict):
        """
        [安全注入] 针对逻辑错误，额外注入防御性提示，防止死循环或越界。
        直接修改 analysis_result 的 strategy 字段。
        """
        category = analysis_result.get("error_category", "")
        diag = analysis_result.get("diagnosis", "")

        if "FIX_LOGIC" in category or "Logic Deadlock" in diag:
            print("  [Auto-Safeguard] Detected Logic Issue. Injecting anti-deadlock prompts...")
            safeguard_prompt = (
                "\n\n[SYSTEM SAFETY WARNING]: "
                "You are fixing a logic error (Deadlock/Timeout). "
                "1. DO NOT create infinite loops (e.g., check loop conditions). "
                "2. DO NOT access memory out of bounds (check coreOffset + currentSize <= total). "
                "3. Use `min()` for size calculation. "
                "4. Ensure queue EnQue/DeQue are paired strictly."
            )

            # 将提示追加到策略中，LLM 在阅读策略时会看到这个警告
            analysis_result["strategy"] += safeguard_prompt

    def _record_diagnosis_to_history(self, history: list, error_info: dict, analysis_result: dict):
        """[历史记录] 将诊断结果存入 History"""
        if history is None: return
        # 如果没有 analysis (如 Pybind/Tiling 暂时没用 analyzer)，则存简略信息
        diag = analysis_result.get("diagnosis", "N/A") if analysis_result else error_info.get("error", "Unknown")
        strat = analysis_result.get("strategy", "N/A") if analysis_result else "General Fix"

        current_record = {
            # [v0.8] 使用更明确的 key 名称，并增加 strict_loop_idx
            "macro_iteration": self.run_state_dict.current_iteration,
            "strict_loop_idx": self._strict_loop_idx,  # [v0.8.1 新增]
            "stage": error_info.get("stage"),
            "diagnosis": diag,
            "strategy": strat
        }
        history.append(current_record)

    def _save_debug_prompt(self, prompt: str, agent_type: str, attempt: int = 0):
        """
        [v0.8 关键修复] Prompt 落盘 - 使用三级编号确保唯一性

        文件名格式: {agent}_M{宏观}_S{严格}_T{重试}.md
        示例:
          - kernel_M1_S0_T0.md  → 第1个行动点, 第1次编译, 第1次尝试
          - kernel_M1_S0_T1.md  → 第1个行动点, 第1次编译, 第2次重试
          - kernel_M1_S1_T0.md  → 第1个行动点, 第2次编译, 第1次尝试
          - kernel_M2_S0_T0.md  → 第2个行动点, 第1次编译, 第1次尝试
        """
        try:
            base_dir = Path(self.config.output_path)
            prompt_dir = base_dir / "prompt" / f"{agent_type}_prompt"
            prompt_dir.mkdir(parents=True, exist_ok=True)

            # [v0.8] 使用三级编号
            macro_iter = self.run_state_dict.current_iteration
            strict_idx = self._strict_loop_idx
            step_id = self._current_step_id

            # 文件名: {agent}_M{宏观}_S{严格}_T{重试}.md
            file_name = f"{agent_type}_M{macro_iter}_S{strict_idx}_T{attempt}.md"
            save_path = prompt_dir / file_name

            # 在文件头部写入元信息，方便后续分析
            header = f"""<!--
================================================================================
Prompt Metadata (v0.8)
================================================================================
Agent Type:          {agent_type}
Macro Iteration:     {macro_iter} (宏观行动点数)
Strict Loop Index:   {strict_idx} (Strict Loop 内编译尝试序号)
Retry Attempt:       {attempt} (单次 dispatch 内的重试次数)
Step ID:             {step_id}
Total Compiles:      {self._total_compile_attempts}
Timestamp:           {time.strftime('%Y-%m-%d %H:%M:%S')}
================================================================================
-->

"""
            with open(save_path, "w", encoding="utf-8") as f:
                f.write(header + prompt)

            print(f"  [Prompt Saved] {file_name}")
        except Exception as e:
            print(f"[Warn] Failed to save prompt: {e}")

    def _apply_code_cleaning(self, code: str, analysis_result: dict = None) -> str:
        """[动态清洗] 正则去毒 + 幻觉去除"""
        new_code = code
        # [适配] 读取 error_category
        category = analysis_result.get("error_category", "") if analysis_result else ""

        # 1. 专家建议清洗
        if "REMOVE_HEADER" in category:
            print(f"  [Auto-Fix] Applying surgical regex for header removal...")
            new_code = re.sub(r'#include\s+["<]register/.*[">]', '// [Auto-Removed Poison Header]', new_code)
            std_libs = r"vector|memory|iostream|map|string|algorithm|cmath|thread|mutex|limits|functional"
            new_code = re.sub(r'#include\s+<(' + std_libs + r')>', '// [Auto-Removed Std Header]', new_code)

        # 2. 智能幻觉清洗 (针对 C++ 代码)
        # 仅当检测到大段代码块结构时启用
        if "{" in code and "}" in code:
            lines = new_code.split('\n')
            clean_lines = []
            
            for line in lines:
                stripped = line.strip()
                if not stripped:
                    clean_lines.append(line)
                    continue
                
                # A. 检查是否包含中文
                has_chinese = any(u'\u4e00' <= c <= u'\u9fff' for c in line)
                
                if has_chinese:
                    # B. 保护机制 1: 检查是否是整行注释 (// 或 /* 开头)
                    if stripped.startswith("//") or stripped.startswith("/*"):
                        clean_lines.append(line)
                        continue

                    # C. 保护机制 2: 检查中文是否包裹在双引号中 (字符串常量)
                    # 简单启发式: 统计双引号数量，如果是偶数且大于0，通常意味着中文在字符串里
                    # (注: 这处理不了转义引号的边缘情况，但在生成代码场景够用了)
                    quote_count = line.count('"')
                    if quote_count >= 2 and quote_count % 2 == 0:
                        # 进一步检查: 除去注释部分后，是否还像代码?
                        code_part = line.split("//")[0].strip()
                        if code_part.endswith(";") or code_part.endswith("{") or code_part.endswith("}") or code_part.endswith(")") or code_part.endswith(","):
                            clean_lines.append(line) # 认为是 valid code (e.g., printf("错误");)
                            continue

                    # D. 保护机制 3: 检查 C++ 语法特征
                    # 幻觉文本通常是自然语言，不会以分号或括号结尾
                    # 只有当行尾不是常见的代码结束符时，才认为是幻觉
                    code_part = line.split("//")[0].strip()
                    is_valid_syntax_end = (
                        code_part.endswith(";") or 
                        code_part.endswith("{") or 
                        code_part.endswith("}") or 
                        code_part.endswith(")") or
                        code_part.endswith(":") or  # case label / public:
                        code_part.startswith("#")   # 预处理指令
                    )

                    if not is_valid_syntax_end:
                        print(f"  [Auto-Clean] Removing suspected hallucination text: {line.strip()[:50]}...")
                        continue # 只有既含中文，又不像代码的行，才删除
                
                clean_lines.append(line)
            new_code = "\n".join(clean_lines)
        return new_code

    def _dump_raw_error(self, error_info: dict, iteration: int, save: bool):
        # 1) 控制台打印（方便你实时看）
        print("[RAW ERROR] stage:", error_info.get("stage"))
        error_str = str(error_info.get("error", ""))
        print("[RAW ERROR] error:\n", error_str[:100])
        if "details" in error_info and error_info.get("details"):
            print("[RAW ERROR] details:\n", str(error_info.get("details", "")))

        # 2) 落盘（方便后续整理知识库）
        if save:
            try:
                base_dir = Path(self.config.output_path)
                dump_dir = base_dir / "raw_error"
                dump_dir.mkdir(parents=True, exist_ok=True)

                iter_num = iteration + 1
                dump_path = dump_dir / f"iter_{iter_num}.json"
                with open(dump_path, "w", encoding="utf-8") as f:
                    json.dump(error_info, f, ensure_ascii=False, indent=2)
                print(f"[RAW ERROR] saved to: {dump_path}")
            except Exception as e:
                print(f"[Warn] Failed to dump raw error: {e}")


    def _check_circuit_breaker(self, content: Any, min_length: int, history: list) -> bool:
        """
        [差异化熔断机制]
        Args:
            content: 解析后的内容 (str 代码 或 dict/json)
            min_length: 最小长度阈值
        """
        is_valid = True
        current_len = 0

        if isinstance(content, str):
            current_len = len(content)
            if current_len < min_length:
                is_valid = False
        elif isinstance(content, dict):  # 针对 Tiling JSON
            # 简单检查 JSON 是否为空或 key 缺失
            if not content:
                is_valid = False
            else:
                # 粗略计算 value 的长度
                current_len = sum(len(str(v)) for v in content.values())
                if current_len < min_length:
                    is_valid = False

        if not is_valid:
            print(f"\n[CRITICAL WARN] Circuit Breaker Triggered! Content len={current_len} < {min_length}")
            if history:
                last_record = history[-1]
                last_record["diagnosis"] += " \n[SYSTEM ERROR]: 上一轮修复代码严重坍塌/截断。"
                last_record["strategy"] += " \n[URGENT FIX]: 上一次生成失败！务必输出完整内容！"
            return False
        return True

    # =========================================================================
    # [核心引擎] 通用重试修复逻辑 (The Engine)
    # =========================================================================
    def _fix_with_retry(
            self,
            agent_type: str,
            error_info: dict,
            context: dict,
            history: list,
            parser_func: Callable,
            min_length: int,
            use_analyzer: bool = False,
            max_retries: int = 3,
            pre_analysis: dict = None,  # [新增] 接收外部传入的 analysis
            **kwargs  # [New] 允许传递额外参数 (如 one_shot_example, step_info) 给 prompt interface
    ) -> Any:

        # 1. 分析 (Analysis)
        # 如果外部传入了 pre_analysis (来自 Smart Dispatch)，直接使用，不再重复调用 Analyzer
        analysis_result = pre_analysis

        if analysis_result is None and use_analyzer:
            # 只有在没有 pre_analysis 且 use_analyzer=True 时才自己分析 (Fallback)
            print(f"  [Debug] {agent_type.capitalize()} Agent Analyzing (Fallback)...")
            code_key_map = {"kernel": "kernel_src", "tiling": "tiling_src", "pybind": "pybind_src"}
            src_code = context.get(code_key_map.get(agent_type, "kernel_src"), "")
            analysis_result = self.analyzer.analyze(error_info, src_code)
            print(f"  [Diagnosis]: {analysis_result.get('diagnosis')}")
            print(f"  [Strategy]:  {analysis_result.get('strategy')}")
            self.run_state_dict.latest_analysis = analysis_result

        if analysis_result:
            self._inject_logic_safeguard(analysis_result)

        self._record_diagnosis_to_history(history, error_info, analysis_result)

        # 2. [新增] 动态 RAG 检索 (API + Reference)
        #    无论是否重写，只要修代码，就查一下文档，防止幻觉
        rag_context = self._retrieve_rag_context(error_info, analysis_result, agent_type)

        # 如果 kwargs 里有 one_shot_example (静态的)，但我们找到了更相关的 dynamic reference
        # 我们可以优先使用动态的，或者合并 (这里选择优先使用动态检索的 ref_code)
        if rag_context.get("is_hit", False):
            print(f"  [RAG] Using dynamic reference code for {agent_type}")
            kwargs["one_shot_example"] = rag_context["ref_code"]  # 覆盖静态 example

        # 3. 原地重试循环
        for attempt in range(max_retries):
            # [Fix] 传递 **kwargs (包含 step_info 和 one_shot_example) 给接口
            prompt = self.config.interface.get_debug_prompt(
                agent_type, context, error_info, history=history, analysis=analysis_result, rag_context=rag_context, **kwargs
            )
            if attempt > 0:
                prompt += "\n\n[SYSTEM NOTICE]: Previous attempt failed. OUTPUT FULL CODE."
            self._save_debug_prompt(prompt, agent_type, attempt)

            response, _ = self.config.running_llm.get_response(prompt)
            # 处理 Think 标签
            response = self.analyzer._extract_think_content(response)
            parsed_content = parser_func(response)

            # 不清洗（可能误杀，后续改进）
            '''
            if isinstance(parsed_content, str):
                parsed_content = self._apply_code_cleaning(parsed_content, analysis_result)
            '''

            if self._check_circuit_breaker(parsed_content, min_length, history):
                print(f"  [Retry Success] {agent_type} fix succeeded at attempt {attempt}.")
                return parsed_content

        print(f"  [Retry Fail] {agent_type} fix failed after {max_retries} retries.")
        return None

    # =========================================================================
    # [Fixer 方法] 分发 和 各个 Agent 的入口
    # =========================================================================
    def _dispatch_fix(self, error_info: dict):
        full_context = self._get_full_context()
        history = getattr(self.run_state_dict, 'debug_history', []) or []
        print("\n" + "=" * 20 + " [Debug] Smart Dispatching " + "=" * 20)

        if not full_context:
            print("  [Warning] full_context is Empty or None!")
        else:
            for key, content in full_context.items():
                # 检查内容是否存在，并计算长度
                length = len(content) if content else 0
                status = "Loaded" if content else "Missing/None"
                # 截取前50个字符预览 (去除换行符方便显示)
                preview = content[:50].replace('\n', '\\n') + "..." if content else "N/A"

                print(f"  - Key: {key:<20} | Size: {length:<6} chars | Status: {status} | Preview: {preview}")
        print("=" * 65 + "\n")

        # [v0.9.4 新增] 提取错误签名，获取历史诊断
        error_signature = self._get_error_signature(error_info)
        failed_diagnoses = self._get_failed_diagnoses_for_error(error_signature)
        
        if failed_diagnoses:
            print(f"  [诊断验证] 检测到同一错误 '{error_signature}' 的历史诊断:")
            for i, d in enumerate(failed_diagnoses[-3:], 1):  # 显示最近3条
                print(f"    {i}. {d[:80]}...")

        # 1. 先进行分析 (Analysis First)
        # v0.5版本默认取 kernel 代码进行分析 (因为大部分错误都在 Kernel)，如果是 tiling 错误，Analysis Agent 也能通过日志看出来
        # v0.6版本默认取 全部 代码进行分析，避免猜变量

        print(f"  [Debug] Calling Analyzer to decide fix target...")
        # [CHANGE] 使用构建好的全量代码
        src_code_for_analysis = self._build_full_context_string(full_context)
        analysis_result = self.analyzer.analyze(error_info, src_code_for_analysis, failed_diagnoses=failed_diagnoses)

        # 保存分析结果供 run 循环使用
        self.run_state_dict.latest_analysis = analysis_result

        # 2. 获取 LLM 决定的修复目标 (suggestion_type)
        # 期望值: "_fix_kernel", "_fix_tiling", "_fix_pybind"
        fix_method_name = analysis_result.get("suggestion_type", "")
        diagnosis = analysis_result.get("diagnosis", "Unknown")

        print(f"  [Diagnosis]: {diagnosis}")
        print(f"  [Executor Dispatch]: LLM suggests calling -> {fix_method_name}")


        # 3. 动态分发
        target_method = None # 兜底设置

        # 安全检查: 方法名是否存在
        if fix_method_name and hasattr(self, fix_method_name):
            target_method = getattr(self, fix_method_name)
        else:
            print(f"  [Warn] Invalid suggestion '{fix_method_name}', falling back to legacy classification.")
            fallback_name = self._classify_error_legacy(error_info)
            target_method = getattr(self, fallback_name)

        # 4. 执行修复
        # 注意: 这里的 analysis_result 已经包含了 strategy 等信息，不需要在 _fix_kernel 里再次分析
        # 但为了保持 _fix_with_retry 的通用性，我们传入 analysis_result 让它跳过内部的 analyze 步骤 (或者复用)
        if target_method:
            target_method(error_info, full_context, history, pre_analysis=analysis_result)
        else:
            print("  [Error] No fix method available!")

        print("=" * 65 + "\n")

    def _fix_joint(self, error_info: dict, context: dict = None, history: list = None, pre_analysis: dict = None, **kwargs):
        """[New] 联合修复 增加 pybind_src 支持"""
        step_info = kwargs.get('step_info')
        if step_info:
            print(f"  [Joint Fix] Semantic Mode: Fixing Step {step_info['step_id']}")
        else:
            print(f"  [Joint Fix] Strict Mode: Fixing based on Error Info")

        result_dict = self._fix_with_retry(
            agent_type="joint",
            error_info=error_info,
            context=context,
            history=history,
            parser_func=parse_json,
            min_length=600,
            use_analyzer=False,  # analyzer 已经在 dispatch 阶段完成了
            max_retries=3,
            pre_analysis=pre_analysis,
            **kwargs  # 透传 step_info
        )
        if isinstance(result_dict, dict):
            if result_dict.get("kernel_src"):
                self.run_state_dict.kernel_src = result_dict["kernel_src"]
            if result_dict.get("host_tiling_src"):
                self.run_state_dict.tiling_src = result_dict["host_tiling_src"]
            if result_dict.get("host_operator_src"):
                self.run_state_dict.operator_src = result_dict["host_operator_src"]
            if result_dict.get("pybind_src"):
                self.run_state_dict.pybind_src = result_dict["pybind_src"]
            print("  [Joint Fix] Updated Kernel, Tiling and Pybind.")

    def _fix_kernel(self, error_info: dict, context: dict, history: list = None, pre_analysis: dict = None, **kwargs):
        """修复 Kernel 代码"""
        # [New] 加载 One-Shot Example 以提供给 Kernel Prompt
        # 加载保底的静态范例
        one_shot_content = self._load_one_shot_example("tiling_each_row.md")
        new_code = self._fix_with_retry(
            agent_type="kernel",
            error_info=error_info,
            context=context,
            history=history,
            parser_func=parse_code,
            min_length=600,
            use_analyzer=False,  # Analysis 已经在 dispatch 阶段完成了
            max_retries=3,
            pre_analysis=pre_analysis,
            one_shot_example = one_shot_content,  # [Key] 传递 Example
            **kwargs
        )
        if new_code:
            self.run_state_dict.kernel_src = new_code

    def _fix_tiling(self, error_info: dict, context: dict, history: list = None, pre_analysis: dict = None, **kwargs):
        """修复 Tiling 代码"""
        result_dict = self._fix_with_retry(
            agent_type="tiling",
            error_info=error_info,
            context=context,
            history=history,
            parser_func=parse_json,
            min_length=100,
            use_analyzer=False,
            max_retries=3,
            pre_analysis=pre_analysis,
            **kwargs
        )
        if result_dict:
            if result_dict.get("host_tiling_src"):
                self.run_state_dict.tiling_src = result_dict.get("host_tiling_src")
            if result_dict.get("host_operator_src"):
                self.run_state_dict.operator_src = result_dict.get("host_operator_src")

    def _fix_pybind(self, error_info: dict, context: dict, history: list = None, pre_analysis: dict = None, **kwargs):
        """修复 Pybind 代码"""
        new_code = self._fix_with_retry(
            agent_type="pybind",
            error_info=error_info,
            context=context,
            history=history,
            parser_func=parse_code,
            min_length=50,
            use_analyzer=False,
            max_retries=3,
            pre_analysis=pre_analysis,
            **kwargs
        )
        if new_code:
            self.run_state_dict.pybind_src = new_code

