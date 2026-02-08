# Copyright (c) 2025 Sun Yansong
# Licensed under the MIT License

"""Debug 专员 Prompt 默认实现
版本：v0.8  :
- 在0.4基础上增加 _extract_criteria_list 方法
- 兼容 v0.8 版本的 acceptance_criteria 新格式 (字典格式: {hard_checks, soft_checks})
- 适配 analysis_agent.py 的 Plan 生成、混合验证架构
"""

from typing import Any, List, Union

from sympy import true

clean = False

class DebugPromptMixin:
    """Debug 专员 Prompt (支持多文件上下文+ 历史记忆 + 智能降噪)"""

    def _clean_error_log(self, log: str, clean) -> str:
        """
        清洗 Ascend NPU 报错日志，移除无意义的寄存器 Dump，保留关键错误信息。
        """
        if not clean:
            return log  # 直接返回原始日志，不清洗
             
        if not log:
            return ""

        lines = log.split('\n')
        cleaned_lines = []

        # 关键词黑名单：出现这些词的行通常是机器码垃圾
        blacklist = [
            "vec error info:", "mte error info:", "ifu error info:",
            "ccu error info:", "cube error info:", "biu error info:",
            "aic error mask:", "para base:", "pc start:",
            "dump info:", "The extend info:", "fixp_error",
            "t-trace-id", 
        ]

        for line in lines:
            # 1. 过滤掉包含黑名单关键词的行
            if any(bad_word in line for bad_word in blacklist):
                continue

            # 2. 过滤纯地址行 (例如 0x12c0c0014000)
            if line.strip().startswith("0x") and len(line.strip()) > 10:
                continue

            # 3. 保留关键错误行
            # 507035 是 Vector Core Exception
            if "Error" in line or "error" in line or "RuntimeError" in line or "code is" in line:
                cleaned_lines.append(line)
            # 保留简短的描述行 (防止把必要的 C++ 报错行删掉)
            elif len(line) < 150:
                cleaned_lines.append(line)

            # 再次截断，防止过长
        if len(cleaned_lines) > 40:
            return "\n".join(cleaned_lines[:15] + ["\n... [中间大量寄存器日志已过滤] ...\n"] + cleaned_lines[-15:])

        return "\n".join(cleaned_lines)

    def _format_history(self, history: List[dict]) -> str:
        if not history:
            return "这是第一次修复尝试 (基于 Iter 1 报错)"
        summary = ""
        # 只取最近 2 次的分析结果
        for idx, record in enumerate(history[-2:]):
            # [v0.8] 兼容新旧两种 key 名称
            iter_num = record.get('macro_iteration', record.get('iteration', -1))
            strict_idx = record.get('strict_loop_idx', '')
            diag = record.get('diagnosis', 'N/A')
            strat = record.get('strategy', 'N/A')

            # 构建迭代标签
            if strict_idx != '':
                iter_label = f"M{iter_num}_S{strict_idx}"
            else:
                iter_label = str(iter_num + 1) if isinstance(iter_num, int) else str(iter_num)

            summary += f"\n--- [失败尝试 #{iter_label}] ---\n"
            summary += f"诊断: {diag}\n"
            summary += f"策略: {strat}\n"
        return summary

    # =========================================================================
    # [v0.8 新增] acceptance_criteria 格式兼容
    # =========================================================================
    def _extract_criteria_list(self, step_info: dict) -> list:
        """
        从 step_info 中提取验收标准列表，兼容新旧格式

        旧格式 (列表):
            acceptance_criteria: ["条件1", "条件2"]

        新格式 (字典):
            acceptance_criteria: {
                "hard_checks": [{"type": "ub_size_check", ...}],
                "soft_checks": ["条件1", "条件2"]
            }

        Returns:
            soft_checks 列表 (给 LLM 看的是软性语义标准)
        """
        if not step_info:
            return []

        criteria = step_info.get('acceptance_criteria', [])

        if isinstance(criteria, dict):
            # v0.8 新格式: 提取 soft_checks
            return criteria.get('soft_checks', [])
        elif isinstance(criteria, list):
            # 旧格式: 直接返回
            return criteria
        else:
            return []

    def get_debug_prompt(self, agent_type: str, code: Any, error: dict, history: list = None, analysis: dict = None,
                         rag_context: dict = None, **kwargs) -> str:
        """
        生成调试修复 Prompt
        [Update] 增加 **kwargs 以支持 one_shot_example 等动态参数

        debug_loop.py 中 用了 kwargs["one_shot_example"] = rag_context["ref_code"] 覆盖机制。
        这意味着如果 RAG 找到了动态参考代码，它会替换掉默认的静态 One-Shot 示例

        debug.py 中 get_debug_prompt 接收 **kwargs 和 rag_context。
        one_shot_example（可能是静态的，也可能是 RAG 覆盖后的动态代码）。
        将它们分别填入 Prompt 的 {example_section} 和 {api_doc_section}


        Args:
            agent_type: 'kernel', 'tiling', 'pybind', 'joint'
            code: 现在的 code 是一个包含所有源码的字典 full_context
                  {
                      'kernel_src': ...,
                      'tiling_src': ...,
                      'operator_src': ...,
                      'pybind_src': ...
                  }
            error: 错误信息字典
        """
        if history is None:
            history = []
        # 在生成 Prompt 前智能清洗与重组
        raw_error = str(error.get('error', ''))
        raw_details = str(error.get('details', ''))

        # 1. 如果 details 为空，但 error 很长(包含堆栈)，说明 Task 把日志全塞进 error 了
        #    这时候我们需要把 error 的内容转移到 details，并清洗
        if not raw_details and len(raw_error) > 300:
            raw_details = raw_error
            # 尝试提取第一行作为摘要，如果第一行太乱，就用固定文案
            first_line = raw_error.split('\n')[0]
            if len(first_line) < 200:
                raw_error = first_line
            else:
                raw_error = "Runtime Error (See Details for logs)"

        # 2. 对两个字段都进行清洗 (防止 Hex Dump 污染)
        clean_error_msg = self._clean_error_log(raw_error, clean)
        clean_details = self._clean_error_log(raw_details, clean)

        # 3. 重新打包 error 字典供后续使用
        #    这样 Prompt 里不会出现几千行的 NPU 寄存器信息
        clean_error_dict = error.copy()
        clean_error_dict['error'] = clean_error_msg
        clean_error_dict['details'] = clean_details

        # [New] 提取 one_shot_example
        # 统一处理 kwargs，确保向后兼容
        one_shot_example = kwargs.get("one_shot_example", None)

        step_info = kwargs.get('step_info', None)

        if agent_type == "kernel":
            return self._get_kernel_debug_prompt(code, clean_error_dict, history, analysis,
                                                 one_shot_example=one_shot_example, rag_context=rag_context,
                                                 step_info=step_info)
        elif agent_type == "joint":
            step_info = kwargs.pop('step_info', None)
            if not step_info:
                # 保底防止 crash
                step_info = {"step_id": "unknown", "goal": "Fix issues", "acceptance_criteria": []}
            return self._get_joint_debug_prompt(code, step_info, history, error=error, analysis=analysis,
                                                rag_context=rag_context, **kwargs)

        elif agent_type == "tiling":
            return self._get_tiling_debug_prompt(code, clean_error_dict, history, analysis,
                                                 one_shot_example=one_shot_example, rag_context=rag_context,
                                                 step_info=step_info)
        elif agent_type == "pybind":
            return self._get_pybind_debug_prompt(code, clean_error_dict, history, analysis,
                                                 one_shot_example=one_shot_example, rag_context=rag_context,
                                                 step_info=step_info)
        else:
            return self._get_kernel_debug_prompt(code, clean_error_dict, history, analysis,
                                                 one_shot_example=one_shot_example, rag_context=rag_context,
                                                 step_info=step_info)

    def _get_kernel_debug_prompt(self, context: dict, error: dict, history: list, analysis: dict = None,
                                 one_shot_example: str = None, rag_context: dict = None, step_info: dict = None) -> str:
        """Kernel 调试 Prompt - 能够看到 Tiling 和 Host 定义"""
        print("这是新的kernel prompt")
        kernel_src = context.get('kernel_src', '')
        tiling_src = context.get('tiling_src', '')
        pybind_src = context.get('pybind_src', '')
        operator_src = context.get('operator_src', '')
        stage = error.get('stage', 'unknown')

        # 1. 构建 Example 字符串块(One-Shot / Dynamic Ref)
        example_section = ""
        if one_shot_example:
            example_section = f"""
## [参考范例 - Reference Code]
以下代码是**系统检索到的最相似算子实现**（或标准模板）。
请重点参考其 **CopyOut操作**、**API 用法**、**内存管理** 和 **代码结构**等 和当前算子相关的用法。
**不要照抄业务逻辑**

```Markdown
{one_shot_example}
```
"""
        # 2. [新增] 构建 RAG API 文档块
        api_doc_section = ""
        if rag_context and rag_context.get("api_docs"):
            api_doc_section = f"""
## [参考知识库 - 关键 API 文档] 
以下是根据报错信息检索到的 Ascend C API 标准定义。 请严格遵守这些函数的参数签名，不要臆造参数！ (特别是 Reduce 类、DataCopy 类接口)

{rag_context['api_docs']} 
"""

        history_str = self._format_history(history)
        current_strategy = "无特殊策略，请根据错误信息自行分析"
        current_diagnosis = "未知错误"

        # [Logic Alignment] 区分 任务描述 (Goal vs Error)
        task_desc_section = ""

        # 情况 A: Planner 驱动 (有 step_info)
        if step_info and str(step_info.get('step_id')) != "unknown":
            goal = step_info.get('goal', '')
            # [v0.8 修复] 使用兼容方法提取 criteria
            criteria_list = self._extract_criteria_list(step_info)
            criteria = "\n".join([f"- {c}" for c in criteria_list])
            task_desc_section = f"""
## [当前开发任务: Step {step_info.get('step_id')}]
必须完成当前任务。
**你的目标**: 
{goal}
**验收标准**:
{criteria}

"""
        # 情况 B: Error 驱动 (Strict Mode)
        else:
            stage = error.get('stage', 'unknown')
            error_summary = str(error.get('details', ''))[:500] + "\n...(详细日志已由专家分析，见上文**当前策略**部分，或者按照[当前开发任务]修改)..."
            task_desc_section = f"""
## [错误信息]
请仔细阅读以下的编译器报错/运行时报错，定位具体的错误行号：
- **阶段**: {stage}
- **错误**: {error_summary}
"""

        # [Fixed] 增强信息展示：同时显示 Category 和 Action
        expert_info = ""
        if analysis:
            current_strategy = analysis.get("strategy", "")
            diagnosis_text = analysis.get("diagnosis", "")
            cat = analysis.get("error_category", "N/A")
            act = analysis.get("suggestion_type", "N/A")
            expert_info = f"""
        **专家诊断认为核心错误是**: {diagnosis_text}
        **错误分类 (Tag)**: {cat}
        **建议修复动作**: {act}
        **你必须执行的修复策略**: 
        >>> {current_strategy} <<<
        """
        else:
            expert_info = "**专家分析**: (Semantic Mode,专家分析未启用)"

        return f"""
你是昇腾 Ascend C Kernel 调试专家。当前 kernel 代码编译或运行出错，请结合全局上下文修复它。**CRITICAL**: You MUST return the FULL content of the file, not just the modified parts. The system will reject incomplete code.
## [重要] Environment: 
CANN 8.1.rc1, Ascend 910B. Use strictly modern 'Ascend C' APIs (namespace AscendC). Avoid deprecated TBE or Tik syntax.

{example_section}
{api_doc_section}

## [重要] 历史失败记录
{history_str}

## 专家分析 (Expert Analysis)
{expert_info}
(注意：上述专家分析是基于历史经验的总结，必须高度重视。但是**不保证一定正确**，你必须与下方的"全局上下文 (Context)" 结合分析，寻找代码错误的根本原因，不要完全依赖专家意见。)

{task_desc_section}

## [参考] 全局上下文 (Context)
为了确保 Kernel 正确，你需要参考以下定义:
**1. Tiling 定义 (tiling.h) **
**约束**: Kernel 内部**严禁**重新定义 Tiling 结构体，必须使用 GET_TILING_DATA 宏获取数据.
```cpp
{tiling_src}
```
**2. Host 端逻辑 (op_host.cpp) **
**约束**: 检查 Tiling 计算逻辑，确认 Host 传递的参数数量和类型。注意: DT_FLOAT 对应 float，DT_FLOAT16 对应 half
```cpp
{operator_src}
```
**3. pybind 接口 (pybind_src.cpp) **
**约束**: 检查 EXEC_NPU_CMD(aclnn..., ...) 调用的算子名称。Kernel 的入口函数名必须与系统生成的调用名匹配
```cpp
{pybind_src}
```

## [待修复] 当前 Kernel 代码 (op_kernel.cpp)
```cpp
{kernel_src}
```

## 要求
- **必须**根据**当前策略**返回修复后**完整的** 全量 op_kernel.cpp 源代码（用 ```cpp 包裹）。**再次强调，必须返回完整的代码，严禁省略！**
- 保持debug连续性。（比如：如果当前采用矢量操作，后续必须继续使用矢量操作。除非 1. 当前策略错误，必须更改；或者 2. 当前debug遇到问题持续无法解决；才允许采用非矢量操作。）
- 返回代码前务必**仔细检查**代码实现是否完整，逻辑是否正确，内存等细节是否安全。
- 如果代码不完整数，有任何截断或者省略，将会被判定为失败！
"""

    def _get_tiling_debug_prompt(self, context: dict, error: dict, history: list, analysis: dict = None,
                                 one_shot_example: str = None, rag_context: dict = None, step_info: dict = None) -> str:
        """Tiling 调试 Prompt- 能够参考 Kernel 的使用方式"""
        print("这是新的tiling prompt (Enabled RAG)")
        kernel_src = context.get('kernel_src', '')
        tiling_src = context.get('tiling_src', '')
        pybind_src = context.get('pybind_src', '')
        operator_src = context.get('operator_src', '')
        stage = error.get('stage', 'unknown')

        history_str = self._format_history(history)
        current_strategy = "无特殊策略，请根据错误信息自行分析"
        current_diagnosis = "未知错误"

        # [New] 构建参考区域
        ref_section = ""
        if one_shot_example:
            ref_section += f"\n## [参考代码]\n```cpp\n{one_shot_example}\n```\n"

        if rag_context and rag_context.get("api_docs"):
            ref_section += f"\n## [相关 API 文档]\nHost 端 API 经常变化，请参考以下检索到的定义：\n{rag_context['api_docs']}\n"

        # [Logic Alignment] 区分 任务描述 (Goal vs Error)
        task_desc_section = ""

        # 情况 A: Planner 驱动 (有 step_info)
        if step_info and str(step_info.get('step_id')) != "unknown":
            goal = step_info.get('goal', '')
            # [v0.8 修复] 使用兼容方法提取 criteria
            criteria_list = self._extract_criteria_list(step_info)
            criteria = "\n".join([f"- {c}" for c in criteria_list])
            task_desc_section = f"""
## [当前开发任务: Step {step_info.get('step_id')}]
必须完成当前任务。
**你的目标**: 
{goal}
**验收标准**:
{criteria}

"""
        # 情况 B: Error 驱动 (Strict Mode)
        else:
            stage = error.get('stage', 'unknown')
            error_summary = str(error.get('details', ''))[:500] + "\n...(详细日志已由专家分析，见上文**当前策略**部分，或者按照[当前开发任务]修改)..."

            task_desc_section = f"""
## [错误信息]
请仔细阅读以下的编译器报错/运行时报错，定位具体的错误行号：
- **阶段**: {stage}
- **错误**: {error_summary}
"""

        # [Fixed] 增强信息展示：同时显示 Category 和 Action
        expert_info = ""
        if analysis:
            current_strategy = analysis.get("strategy", "")
            diagnosis_text = analysis.get("diagnosis", "")
            cat = analysis.get("error_category", "N/A")
            act = analysis.get("suggestion_type", "N/A")
            expert_info = f"""
                **专家诊断认为核心错误是**: {diagnosis_text}
                **错误分类 (Tag)**: {cat}
                **建议修复动作**: {act}
                **你必须执行的修复策略**: 
                >>> {current_strategy} <<<
                """
            expert_info += """
            \n[特别提示] 
            专家策略中提到的变量名（如 vector_size）可能与当前代码中的变量名（如 tileSize, tileLength）不完全一致。
            请根据代码逻辑，找到**实际控制切分大小**的那个变量，并对其应用修复策略。
            不要因为变量名不匹配就放弃修改！
            """
        else:
            expert_info = "**专家分析**: (Semantic Mode,专家分析未启用)"

        return f"""
你是昇腾 Ascend C Host 端算子开发与 Tiling 策略专家。当前 tiling 代码编译或运行出错，请结合全局上下文修复它。**CRITICAL**: You MUST return the FULL content of the file, not just the modified parts. The system will reject incomplete code.
## [重要] Environment: 
CANN 8.1.rc1, Ascend 910B. Use strictly modern 'Ascend C' APIs (namespace AscendC). Avoid deprecated TBE or Tik syntax.

{ref_section}
请重点参考其 **CopyOut操作**、**API 用法**、**内存管理** 和 **代码结构**等 和当前算子相关的用法。
**不要照抄业务逻辑**

## [重要] 历史失败记录
{history_str}

## 专家分析 (Expert Analysis)
{expert_info}
(注意：上述专家分析是基于历史经验的总结，必须高度重视。但是**不保证一定正确**，你必须与下方的"全局上下文 (Context)" 结合分析，寻找代码错误的根本原因，不要完全依赖专家意见。)

{task_desc_section}

## [参考] 全局上下文 (Context)
为了确保 **Tiling 定义 (tiling.h)** 和 **Host 端逻辑 (op_host.cpp)**正确，你需要参考以下定义:
**1. 当前 Kernel 代码 (op_kernel.cpp)**
```cpp
{kernel_src}
```

**2. 当前 pybind 接口 (pybind_src.cpp) **
```cpp
{pybind_src}
```

## [待修复]  Host 端代码
**1. op_host.cpp**
```cpp
{operator_src}
```
**2. tiling.h**
```cpp
{tiling_src}
```
## [要求] 返回 JSON 格式
**再次强调，必须返回完整的代码，严禁省略！**
- 保持debug连续性。（比如：如果当前采用矢量操作，后续必须继续使用矢量操作。除非 1. 当前策略错误，必须更改；或者 2. 当前debug遇到问题持续无法解决；才允许采用非矢量操作。）
- 如果代码不完整数，有任何截断或者省略，将会被判定为失败！
```json
{{
  "host_tiling_src": "修复后的 tiling.h 完整代码",
  "host_operator_src": "修复后的 op_host.cpp 完整代码"
}}
```
"""

    def _get_pybind_debug_prompt(self, context: dict, error: dict, history: list, analysis: dict = None,
                                 one_shot_example: str = None, rag_context: dict = None, step_info: dict = None) -> str:
        """Pybind 调试 Prompt- 能够参考 Kernel 和 Tiling的使用方式"""
        print("这是新的pybind prompt (Enabled RAG)")
        kernel_src = context.get('kernel_src', '')
        tiling_src = context.get('tiling_src', '')
        pybind_src = context.get('pybind_src', '')
        operator_src = context.get('operator_src', '')
        stage = error.get('stage', 'unknown')

        history_str = self._format_history(history)
        current_strategy = "无特殊策略，请根据错误信息自行分析"
        current_diagnosis = "未知错误"

        # [New] 构建参考区域
        ref_section = ""
        if one_shot_example:
            ref_section += f"\n## [参考代码]\n```cpp\n{one_shot_example}\n```\n"

        if rag_context and rag_context.get("api_docs"):
            ref_section += f"\n## [相关 API 文档]\nPyTorch/Ascend 绑定接口参考：\n{rag_context['api_docs']}\n"

        # [Logic Alignment] 区分 任务描述 (Goal vs Error)
        task_desc_section = ""

        # 情况 A: Planner 驱动 (有 step_info)
        if step_info and str(step_info.get('step_id')) != "unknown":
            goal = step_info.get('goal', '')
            # [v0.8 修复] 使用兼容方法提取 criteria
            criteria_list = self._extract_criteria_list(step_info)
            criteria = "\n".join([f"- {c}" for c in criteria_list])
            task_desc_section = f"""
## [当前开发任务: Step {step_info.get('step_id')}]
必须完成当前任务。
**你的目标**: 
{goal}
**验收标准**:
{criteria}

"""
        # 情况 B: Error 驱动 (Strict Mode)
        else:
            stage = error.get('stage', 'unknown')
            error_summary = str(error.get('details', ''))[:500] + "\n...(详细日志已由专家分析，见上文**当前策略**部分，或者按照[当前开发任务]修改)..."

            task_desc_section = f"""
## [错误信息]
请仔细阅读以下的编译器报错/运行时报错，定位具体的错误行号：
- **阶段**: {stage}
- **错误**: {error_summary}
"""

        # [Fixed] 增强信息展示：同时显示 Category 和 Action
        expert_info = ""
        if analysis:
            current_strategy = analysis.get("strategy", "")
            diagnosis_text = analysis.get("diagnosis", "")
            cat = analysis.get("error_category", "N/A")
            act = analysis.get("suggestion_type", "N/A")
            expert_info = f"""
                **专家诊断认为核心错误是**: {diagnosis_text}
                **错误分类 (Tag)**: {cat}
                **建议修复动作**: {act}
                **你必须执行的修复策略**: 
                >>> {current_strategy} <<<
                """
        else:
            expert_info = "**专家分析**: (Semantic Mode,专家分析未启用)"

        return f"""
你是昇腾 Ascend C Kernel 调试专家。当前 pybind 代码编译或运行出错，请结合全局上下文修复它。**CRITICAL**: You MUST return the FULL content of the file, not just the modified parts. The system will reject incomplete code.
## [重要] Environment: 
CANN 8.1.rc1, Ascend 910B. Use strictly modern 'Ascend C' APIs (namespace AscendC). Avoid deprecated TBE or Tik syntax.

{ref_section}
请重点参考其 **CopyOut操作**、**API 用法**、**内存管理** 和 **代码结构**等 和当前算子相关的用法。
**不要照抄业务逻辑**

## [重要] 历史失败记录
{history_str}

## 专家分析 (Expert Analysis)
{expert_info}
(注意：上述专家分析是基于历史经验的总结，必须高度重视。但是**不保证一定正确**，你必须与下方的"全局上下文 (Context)" 结合分析，寻找代码错误的根本原因，不要完全依赖专家意见。)

{task_desc_section}


## [参考] 全局上下文 (Context)
为了确保 **Tiling 定义 (tiling.h)** 和 **Host 端逻辑 (op_host.cpp)**正确，你需要参考以下定义:
**1. 当前 Kernel 代码 (op_kernel.cpp)**
```cpp
{kernel_src}
```

**2. Tiling 定义 (tiling.h) **
**约束**: Kernel 内部**严禁**重新定义 Tiling 结构体，必须使用 GET_TILING_DATA 宏获取数据.
```cpp
{tiling_src}
```
**3. Host 端逻辑 (op_host.cpp) **
**约束**: 检查 Tiling 计算逻辑，确认 Host 传递的参数数量和类型。注意: DT_FLOAT 对应 float，DT_FLOAT16 对应 half
```cpp
{operator_src}
```

## [待修复] 当前 pybind 接口 (pybind_src.cpp)
```cpp
{pybind_src}
```

## 要求
返回完整的修复后 pybind 代码（用 ```cpp 包裹）
**再次强调，必须返回完整的代码，严禁省略！**
- 保持debug连续性。（比如：如果当前采用矢量操作，后续必须继续使用矢量操作。除非 1. 当前策略错误，必须更改；或者 2. 当前debug遇到问题持续无法解决；才允许采用非矢量操作。）
- 如果代码不完整数，有任何截断或者省略，将会被判定为失败！
"""

    def _get_joint_debug_prompt(self, context: dict, step_info: dict, history: list = None, rag_context: dict = None,
                                **kwargs) -> str:
        """
        [New] 联合修复 Prompt (Host + Device)
        兼容 Goal-Driven (Semantic) 和 Error-Driven (Strict) 两种模式
        """
        print("这是新的joint prompt (Enabled RAG)")
        kernel_src = context.get('kernel_src', '')
        tiling_src = context.get('tiling_src', '')
        pybind_src = context.get('pybind_src', '')
        operator_src = context.get('operator_src', '')

        history_str = self._format_history(history)

        # [New] 提取 RAG 和 Expert Info (从 kwargs 中解包)
        if rag_context is None:
            rag_context = {}
        analysis = kwargs.get('analysis', {})
        error = kwargs.get('error', {})  # 从 kwargs 获取原始 error

        # 1. 构建参考资料 (RAG)
        one_shot_example = kwargs.get("one_shot_example", "")

        ref_section = ""
        if rag_context.get("api_docs"):
            ref_section += f"\n## [相关 API 文档]\n{rag_context['api_docs']}\n"
        if rag_context.get("ref_code"):
            ref_section += f"\n## [参考代码 (相似算子)]\n{rag_context['ref_code']}\n"
        elif one_shot_example:
            # RAG 没结果时，展示保底静态代码
            ref_section += f"\n## [参考范例 (Template)]\n```cpp\n{one_shot_example}\n```\n"

        # 2. 构建任务描述 (Goal vs Error)
        # 如果是 Plan 执行阶段，step_info 有意义；如果是 Strict Fix 阶段，error 有意义。
        task_desc = ""
        if str(step_info.get('step_id')) != "unknown":
            # Semantic / Plan Mode
            # [v0.8 修复] 使用兼容方法提取 criteria
            criteria_list = self._extract_criteria_list(step_info)
            criteria_str = chr(10).join([f"- {c}" for c in criteria_list])
            task_desc = f"""
        ## [当前任务: Step {step_info['step_id']}]
        必须完成当前任务。
        **目标**: {step_info['goal']}
        **验收标准**:
        {criteria_str}
        """
        else:
            # Strict / Dispatch Mode (当 step_info 为空时)
            clean_err = self._clean_error_log(str(error.get('error', '')), clean)
            task_desc = f"""
        ## [紧急修复任务: 编译/运行失败]
        **当前阶段**: {error.get('stage', 'unknown')}
        **报错摘要**: 
        {clean_err[:800]}
        """

        # 3. 专家建议
        expert_section = ""
        if analysis:
            current_strategy = analysis.get("strategy", "")
            diagnosis_text = analysis.get("diagnosis", "")
            cat = analysis.get("error_category", "N/A")
            act = analysis.get("suggestion_type", "N/A")
            expert_section = f"""
        ## [专家诊断]
        **专家诊断认为核心错误是**: {diagnosis_text}
                **错误分类 (Tag)**: {cat}
                **建议修复动作**: {act}
                **你必须执行的修复策略**: 
                >>> {current_strategy} <<<
                """
        else:
            expert_section = "**专家分析**: (未启用或未生成)"
        return f"""
你是 Ascend C 算子全栈专家。你需要联合修改 **Host Tiling 定义 (协议)**、**Host Tiling 逻辑 (生产者)**、**Kernel 实现 (消费者)** 和 **pybind 接口** 中必要的文件，以确保它们完美对齐。
**必须返回全量完整的代码，严禁省略！**
## [重要] Environment: 
CANN 8.1.rc1, Ascend 910B. Use strictly modern 'Ascend C' APIs (namespace AscendC). Avoid deprecated TBE or Tik syntax.

{ref_section}
请重点参考其 **CopyOut操作**、**API 用法**、**内存管理** 和 **代码结构**等 和当前算子相关的用法。
**不要照抄业务逻辑**

{task_desc}

{expert_section}

## [重要] 历史失败记录
{history_str}

## [代码上下文]
**1. tiling.h (接口定义)**
```cpp
{tiling_src}
```

**2. op_host.cpp (Host端 Tiling 计算逻辑 - 生产者)**
```cpp
{operator_src}
```

**3. op_kernel.cpp (Device端 Kernel 实现 - 消费者)**
```cpp
{kernel_src}
```

**4. 当前 pybind 接口 (pybind_src.cpp)
```cpp
{pybind_src}
```

## [要求]
**1. 请先在 <think>...</think> 标签中分析当前 TilingData 结构体是否一致，op_host 中的计算逻辑是否与 Kernel 的使用逻辑匹配，pybind_src使用是否合规，以及需要如何修改。
**2. 返回修复后的4个**完整**原代码文件内容 (如果某个文件无需修改，也请返回完整原代码)。**再次强调，必须返回完整的代码，严禁省略！**
- 如果代码不完整数，有任何截断或者省略，将会被判定为失败！
- 保持debug连续性。（比如：如果当前采用矢量操作，后续必须继续使用矢量操作。除非 1. 当前策略错误，必须更改；或者 2. 当前debug遇到问题持续无法解决；才允许采用非矢量操作。）

## [输出格式]
<think> 分析过程... </think>
**必须**是JSON format:
```json
{{
    "host_tiling_src": "修复后的完整 tiling.h",
    "host_operator_src": "修复后的完整 op_host.cpp",
    "kernel_src": "修复后的完整 op_kernel.cpp",
    "pybind_src": "修复后的完整 pybind_src.cpp"
}}
```
"""