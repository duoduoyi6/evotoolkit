# evotoolkit-master\examples\cann_init\agent\knowledge_learner.py
#!/usr/bin/env python3
# Copyright (c) 2025 Yansong Sun
# Licensed under the MIT License
"""
================================================================================
Knowledge Learner v2.0 - 增强版知识学习器
================================================================================
核心改进:
1. [代码审计] 利用全量代码 (kernel/host/tiling/pybind) 进行深度分析
2. [诊断验证] 验证诊断方向是否正确，修复策略是否触及根因
3. [阶段区分] 不同阶段跃迁采用不同的验证策略
4. [质量标注] 添加置信度、性能、实现质量等标注
5. [防误导机制] compile→correctness 阶段特殊处理，防止误导性规则
================================================================================
"""
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from evotoolkit.evo_method.cann_initer.parsers import parse_json
from _config import (
    get_llm, get_knowledge_base, get_test_config, load_python_ref,
    ensure_output_dir, KNOWLEDGE_CANDIDATES_DIR
)


# =========================================================================
# 阶段跃迁价值评估
# =========================================================================
STAGE_TRANSITION_CONFIG = {
    # (prev_stage, curr_stage): {config}
    ("compile", "correctness"): {
        "value_level": "MEDIUM",
        "risk_level": "HIGH",  # correctness 阶段错误根因多样，诊断可能不准
        "require_code_audit": True,
        "require_diagnosis_validation": True,
        "min_confidence_for_kb": 0.5,
        "notes": "compile→correctness: 诊断可能只触及表面，需验证修复是否真正解决问题"
    },
    ("compile", "success"): {
        "value_level": "HIGHEST",
        "risk_level": "LOW",
        "require_code_audit": True,
        "require_diagnosis_validation": False,
        "min_confidence_for_kb": 0.7,
        "notes": "compile→success: 一步到位的修复，价值较高"
    },
    ("correctness", "success"): {
        "value_level": "HIGHEST",
        "risk_level": "LOW",
        "require_code_audit": True,
        "require_diagnosis_validation": True,  # 必须精确匹配
        "min_confidence_for_kb": 0.7,
        "notes": "correctness→success: 最高价值，features/reason/fix 必须精确"
    },
    ("unknown", "success"): {
        "value_level": "HIGHEST",
        "risk_level": "MEDIUM",
        "require_code_audit": True,
        "require_diagnosis_validation": True,
        "min_confidence_for_kb": 0.7,
        "notes": "unknown→success: 需要额外验证"
    },
}

# 默认配置
DEFAULT_TRANSITION_CONFIG = {
    "value_level": "LOW",
    "risk_level": "HIGH",
    "require_code_audit": True,
    "require_diagnosis_validation": True,
    "min_confidence_for_kb": 0.75,
    "notes": "未知阶段跃迁，需谨慎处理"
}


class KnowledgeLearner:
    """增强版知识学习器 - 综合利用全量信息进行知识提取"""
    
    def __init__(self, kb_path="knowledge_base.json", candidates_dir=KNOWLEDGE_CANDIDATES_DIR):
        self.kb_path = Path(kb_path)
        self.candidates_dir = Path(candidates_dir)
        self.llm = get_llm()
        # 用于存储处理日志
        self.processing_log = []

    def load_current_kb(self) -> List[Dict]:
        """加载当前知识库"""
        if self.kb_path.exists():
            with open(self.kb_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return []

    def save_kb(self, rules: List[Dict]):
        """保存知识库"""
        with open(self.kb_path, 'w', encoding='utf-8') as f:
            json.dump(rules, f, indent=2, ensure_ascii=False)

    def learn(self):
        """主学习流程 - 增强版"""
        if not self.candidates_dir.exists():
            print(f"[Learner] Candidate dir not found: {self.candidates_dir}")
            return

        current_rules = self.load_current_kb()
        rule_map = {r['title']: r for r in current_rules}

        files = list(self.candidates_dir.glob("*.json"))
        files = [f for f in files if not f.name.endswith(".processed")]

        if not files:
            print("[Learner] No new candidates found.")
            return

        print(f"[Learner v2.0] Found {len(files)} new candidates. Starting enhanced analysis...")

        for sample_file in files:
            print(f"\n{'='*60}")
            print(f"[Learner] Processing {sample_file.name}...")
            print('='*60)
            
            try:
                with open(sample_file, 'r', encoding='utf-8') as f:
                    sample = json.load(f)

                # ============================================
                # Phase 1: 预分析 - 确定阶段跃迁类型和配置
                # ============================================
                prev_stage = sample.get('prev_stage', 'unknown')
                curr_stage = sample.get('curr_stage', 'unknown')
                transition_key = (prev_stage, curr_stage)
                transition_config = STAGE_TRANSITION_CONFIG.get(
                    transition_key, DEFAULT_TRANSITION_CONFIG
                )
                
                print(f"  [Stage Transition] {prev_stage} → {curr_stage}")
                print(f"  [Value Level] {transition_config['value_level']}")
                print(f"  [Risk Level] {transition_config['risk_level']}")

                # ============================================
                # Phase 2: 代码审计 - 深度分析代码质量
                # ============================================
                code_audit_result = None
                if transition_config['require_code_audit']:
                    print("  [Phase 2] Performing code audit...")
                    code_audit_result = self._audit_code_quality(sample)
                    print(f"    Code Quality: {code_audit_result.get('quality_score', 'N/A')}/10")
                    print(f"    Implementation: {code_audit_result.get('implementation_assessment', 'N/A')[:80]}...")

                # ============================================
                # Phase 3: 诊断验证 - 验证诊断是否正确
                # ============================================
                diagnosis_validation = None
                if transition_config['require_diagnosis_validation']:
                    print("  [Phase 3] Validating diagnosis direction...")
                    diagnosis_validation = self._validate_diagnosis(sample, code_audit_result)
                    print(f"    Diagnosis Correct: {diagnosis_validation.get('is_diagnosis_correct', 'Unknown')}")
                    print(f"    Strategy Correct: {diagnosis_validation.get('is_strategy_correct', 'Unknown')}")

                # ============================================
                # Phase 4: 综合决策 - 是否加入知识库
                # ============================================
                print("  [Phase 4] Making final decision...")
                decision = self._make_comprehensive_decision(
                    sample=sample,
                    current_rules=current_rules,
                    transition_config=transition_config,
                    code_audit=code_audit_result,
                    diagnosis_validation=diagnosis_validation
                )

                if decision:
                    self._apply_decision(decision, current_rules, rule_map)

                # 标记已处理
                sample_file.rename(sample_file.with_suffix('.json.processed'))

            except Exception as e:
                print(f"  [Learner Error] Failed to process {sample_file}: {e}")
                import traceback
                traceback.print_exc()

        # 保存更新后的知识库
        final_rules = list(rule_map.values())
        self.save_kb(final_rules)
        print(f"\n[Learner v2.0] Knowledge Base updated. Total rules: {len(final_rules)}")

    def _audit_code_quality(self, sample: Dict) -> Dict:
        """
        [Phase 2] 代码质量审计
        分析全量代码，评估:
        1. 实现是否在正确方向上
        2. 算子性能如何
        3. 代码质量（可读性、健壮性）
        4. 是否有潜在问题
        """
        kernel_code = sample.get('kernel_code', '')
        host_code = sample.get('host_code', '')
        tiling_code = sample.get('tiling_code', '')
        pybind_code = sample.get('pybind_code', '')

        '''
        # 截断过长代码，但保留关键部分
        kernel_summary = self._summarize_code(kernel_code, max_lines=300)
        host_summary = self._summarize_code(host_code, max_lines=300)
        '''

        raw_error = sample.get('raw_error', {})
        error_stage = raw_error.get('stage', 'unknown')
        
        prompt = f"""
You are a Senior Ascend C Code Auditor. Analyze the following operator implementation.
## [重要] Environment: CANN 8.1.rc1, Ascend 910B

## [Task]
Evaluate the code quality and correctness of this operator implementation that has passed the **{sample.get('curr_stage', 'unknown')}** stage.

## [Code to Audit]

### Kernel Code (核心计算逻辑):
```cpp
{kernel_code}
```

### Host/Tiling Code (Host 端 Tiling 逻辑):
**Host_code**
```cpp
{host_code}
```
**Tiling Code**
```cpp
{tiling_code}
```

### Pybind Interface:
```cpp
{pybind_code if pybind_code else 'N/A'}
```

## [Previous Error Context]
- Error Stage: {error_stage}
- Error Message (truncated): {str(raw_error.get('error', ''))[:1500]}

## [Evaluation Criteria]
**As long as the coding approach is correct, the score shouldn't be too low. Otherwise, the knowledge base will not be able to acquire any knowledge.**
1. **Implementation Direction**: Is the algorithm approach correct for this operator type? 
2. **Memory Management**: Are UB allocations, DataCopy alignments, and buffer management correct?
3. **Vector Operation Alignment**: Are vector operation lengths properly aligned (32-byte for DataCopy, 8-float for vector ops)?
4. **Performance**: Is the implementation efficient? (分块策略、数据复用、避免冗余计算) **Even if the performance is not the best, it can still be acceptable as long as it is a feasible and correct approach.**
5. **Robustness**: Edge case handling, boundary checks, error handling
6. **Code Quality**: Readability, maintainability, naming conventions.

## [Output Format]
Return JSON only:
{{
    "quality_score": <0-10>,
    "implementation_assessment": "<Brief assessment of implementation correctness>",
    "performance_assessment": "<Performance evaluation: GOOD/ACCEPTABLE/POOR>",
    "performance_notes": "<Specific performance observations>",
    "identified_issues": ["<issue1>", "<issue2>", ...],
    "identified_strengths": ["<strength1>", "<strength2>", ...],
    "alignment_correctness": true/false,
    "memory_management_correctness": true/false,
    "is_production_ready": true/false,
    "improvement_suggestions": ["<suggestion1>", ...]
}}
"""
        response, _ = self.llm.get_response(prompt, temperature=0.1)
        try:
            return parse_json(response)
        except:
            return {
                "quality_score": 3,
                "implementation_assessment": "LLM解析失败，无法评估",
                "performance_assessment": "UNKNOWN",
                "identified_issues": [],
                "identified_strengths": [],
                "is_production_ready": False
            }

    def _validate_diagnosis(self, sample: Dict, code_audit: Optional[Dict]) -> Dict:
        """
        [Phase 3] 诊断验证
        验证原始诊断和修复策略是否正确触及问题根因
        """
        diagnosis = sample.get('effective_diagnosis', '')
        strategy = sample.get('effective_strategy', '')
        error_category = sample.get('error_category', 'OTHER')
        action_decision = sample.get('action_decision', 'unknown')
        
        raw_error = sample.get('raw_error', {})
        error_msg = str(raw_error.get('error', ''))[:1500]
        
        prev_stage = sample.get('prev_stage', 'unknown')
        curr_stage = sample.get('curr_stage', 'unknown')
        
        # 获取代码审计的关键信息
        audit_issues = code_audit.get('identified_issues', []) if code_audit else []
        audit_assessment = code_audit.get('implementation_assessment', '') if code_audit else ''
        
        prompt = f"""
You are a Senior Debug Strategist. Validate whether the diagnosis and fix strategy correctly addressed the cause.
**Even if it doesn't address the root cause (For example: dealing with minor details and issues), as long as it is not a wrong modification direction (Reference "[Critical Check for compile→correctness]"), it is still considered effective.**

## [Context]
- Stage Transition: {prev_stage} → {curr_stage}
- Error Category: {error_category}
- Action Taken: {action_decision}

## [Original Error]
{error_msg}

## [Diagnosis Given]
{diagnosis}

## [Fix Strategy Applied]
{strategy}

## [Code Audit Findings]
Assessment: {audit_assessment}
Issues Found: {audit_issues}

## [Validation Questions]
[vital]: **Even if it doesn't address the root cause (For example: dealing with minor details and issues), as long as it is not a wrong modification direction (Reference "[Critical Check for compile→correctness]"), it is still considered effective.**
1. **Diagnosis Accuracy**: Does the diagnosis correctly identify the ROOT CAUSE of the error, or just the symptom?
2. **Strategy Effectiveness**: Does the fix strategy address the root cause, or just patch the symptom?
3. **Potential Misdirection**: Could this diagnosis mislead future similar cases?
   - For `compile → correctness` transitions: The error might have MULTIPLE causes; is this diagnosis too narrow?
   - For `correctness → success` transitions: Is the fix PRECISELY targeted?
4. **Generalizability**: Can this fix be generalized to a pattern, or is it too case-specific?

## [Critical Check for compile→correctness]
If the transition is `compile → correctness`, be EXTRA CAUTIOUS:
- Correctness errors often have MULTIPLE root causes
- A "successful" compilation fix might just defer the real problem
- The diagnosis might be MISLEADING if it only addresses compilation, not correctness

## [Output Format]
Return JSON only:
{{
    "is_diagnosis_correct": true/false,
    "diagnosis_confidence": <0.0-1.0>,
    "diagnosis_issues": ["<issue1>", ...],
    "is_strategy_correct": true/false,
    "strategy_confidence": <0.0-1.0>,
    "strategy_issues": ["<issue1>", ...],
    "potential_misdirection_risk": "LOW/MEDIUM/HIGH",
    "misdirection_explanation": "<Why this might mislead>",
    "generalizability": "HIGH/MEDIUM/LOW",
    "refined_diagnosis": "<Corrected/improved diagnosis if needed, or 'N/A'>",
    "refined_strategy": "<Corrected/improved strategy if needed, or 'N/A'>",
    "kb_entry_recommendation": "SAFE_TO_ADD/NEED_REFINEMENT/REJECT",
    "recommendation_reason": "<Why>"
}}
"""
        response, _ = self.llm.get_response(prompt, temperature=0.1)
        try:
            return parse_json(response)
        except:
            return {
                "is_diagnosis_correct": False,
                "diagnosis_confidence": 0.5,
                "is_strategy_correct": False,
                "strategy_confidence": 0.5,
                "potential_misdirection_risk": "HIGH",
                "kb_entry_recommendation": "REJECT",
                "recommendation_reason": "LLM解析失败"
            }

    def _make_comprehensive_decision(
        self,
        sample: Dict,
        current_rules: List[Dict],
        transition_config: Dict,
        code_audit: Optional[Dict],
        diagnosis_validation: Optional[Dict]
    ) -> Optional[Dict]:
        """
        [Phase 4] 综合决策
        结合所有分析结果，决定如何更新知识库
        """
        # ============================================
        # Step 1: 计算综合置信度
        # ============================================
        confidence_factors = []
        curr_stage = sample.get('curr_stage', 'unknown')
        if curr_stage == 'success':
            confidence_factors.append(0.9)  # 成功本身就是重要的验证信号
        
        # Factor 1: 代码质量
        if code_audit:
            quality_score = code_audit.get('quality_score', 5)
            # [修改] 将 quality_score 映射到更宽松的范围: 
            # 原: 3分→0.3, 6分→0.6, 10分→1.0
            # 新: 3分→0.65, 6分→0.8, 10分→1.0 (公式: 0.5 + score/20)
            adjusted_quality = 0.5 + quality_score / 20
            confidence_factors.append(adjusted_quality)

            '''
            # 如果代码有严重问题，降低置信度
            if not code_audit.get('alignment_correctness', True):
                confidence_factors.append(0.5)
            if not code_audit.get('memory_management_correctness', True):
                confidence_factors.append(0.5)
            '''
        # Factor 2: 诊断验证
        if diagnosis_validation:
            diag_conf = diagnosis_validation.get('diagnosis_confidence', 0.5)
            diag_conf = 0.3 + diag_conf * 0.4
            strat_conf = diagnosis_validation.get('strategy_confidence', 0.5)
            strat_conf = 0.3 + strat_conf * 0.4
            
            confidence_factors.append((diag_conf + strat_conf) / 2)
            
            # 误导风险检查
            misdirection_risk = diagnosis_validation.get('potential_misdirection_risk', 'MEDIUM')
            if misdirection_risk == 'HIGH':
                confidence_factors.append(0.5)
            elif misdirection_risk == 'MEDIUM':
                confidence_factors.append(0.8)
            elif misdirection_risk == 'LOW':
                confidence_factors.append(1.0)
            else:
                confidence_factors.append(0.3)
        
        # 计算最终置信度
        final_confidence = sum(confidence_factors) / len(confidence_factors) if confidence_factors else 0.5
        min_confidence = transition_config.get('min_confidence_for_kb', 0.6)
        
        print(f"    Confidence Score: {final_confidence:.2f} (min required: {min_confidence})")
        
        # ============================================
        # Step 2: 检查是否应该拒绝
        # ============================================
        should_reject = False
        reject_reason = ""
        
        # 检查诊断验证的推荐
        if diagnosis_validation:
            kb_recommendation = diagnosis_validation.get('kb_entry_recommendation', 'SAFE_TO_ADD')
            if kb_recommendation == 'REJECT':
                should_reject = True
                reject_reason = diagnosis_validation.get('recommendation_reason', 'Validation rejected')
        
        # 检查置信度
        if final_confidence < min_confidence:
            should_reject = True
            reject_reason = f"Confidence {final_confidence:.2f} < required {min_confidence}"
        
        # 特殊处理: compile → correctness 的高风险情况
        prev_stage = sample.get('prev_stage', 'unknown')
        curr_stage = sample.get('curr_stage', 'unknown')
        if prev_stage == 'compile' and curr_stage == 'correctness':
            if diagnosis_validation and diagnosis_validation.get('potential_misdirection_risk') == 'HIGH':
                should_reject = True
                reject_reason = "compile→correctness with HIGH misdirection risk"
        
        if should_reject:
            print(f"    [Decision: REJECT] {reject_reason}")
            return {
                "action": "SKIP",
                "reason": f"Auto-rejected: {reject_reason}",
                "confidence": final_confidence
            }
        
        # ============================================
        # Step 3: 生成知识库条目 (使用 LLM)
        # ============================================
        return self._generate_kb_entry(
            sample=sample,
            current_rules=current_rules,
            code_audit=code_audit,
            diagnosis_validation=diagnosis_validation,
            final_confidence=final_confidence,
            transition_config=transition_config
        )

    def _generate_kb_entry(
        self,
        sample: Dict,
        current_rules: List[Dict],
        code_audit: Optional[Dict],
        diagnosis_validation: Optional[Dict],
        final_confidence: float,
        transition_config: Dict
    ) -> Optional[Dict]:
        """生成最终的知识库条目"""
        
        raw_error_dict = sample.get('raw_error', {})
        raw_error_str = str(raw_error_dict.get('error', ''))[:1500]
        diagnosis = sample.get('effective_diagnosis', '')
        strategy = sample.get('effective_strategy', '')
        prev_stage = sample.get('prev_stage', 'unknown')
        curr_stage = sample.get('curr_stage', 'unknown')
        expert_category = sample.get('error_category', 'OTHER')
        expert_action = sample.get('action_decision', 'unknown')
        
        # 使用验证后的诊断/策略（如果有改进建议）
        if diagnosis_validation:
            refined_diag = diagnosis_validation.get('refined_diagnosis', '')
            refined_strat = diagnosis_validation.get('refined_strategy', '')
            if refined_diag and refined_diag != 'N/A':
                diagnosis = f"[Refined] {refined_diag}\n[Original] {diagnosis}"
            if refined_strat and refined_strat != 'N/A':
                strategy = f"[Refined] {refined_strat}\n[Original] {strategy}"
        
        # 构建代码审计摘要
        audit_summary = ""
        if code_audit:
            audit_summary = f"""
- Quality Score: {code_audit.get('quality_score', 'N/A')}/10
- Performance: {code_audit.get('performance_assessment', 'N/A')}
- Performance Notes: {code_audit.get('performance_notes', 'N/A')}
- Issues: {code_audit.get('identified_issues', [])}
- Strengths: {code_audit.get('identified_strengths', [])}
"""
        
        # 构建现有 KB 索引
        kb_context = ""
        for idx, r in enumerate(current_rules):
            kb_context += f"Rule {idx}: [{r['title']}]\n   Feature: {r.get('feature', 'N/A')}\n"
        
        # =====================================================================
        # [修改点 1] 更新 prompt 中的 JSON Schema，移除 metadata 字段
        # 原结构包含 metadata 嵌套对象，现改为扁平的5字段结构
        # =====================================================================
        prompt = f"""
You are the Chief Knowledge Architect for an Ascend C Operator Development System.
Your goal is to maintain a high-quality, non-redundant, pattern-driven Knowledge Base (KB).

## [重要] Environment: 
CANN 8.1.rc1, Ascend 910B. Use strictly modern 'Ascend C' APIs (namespace AscendC).

## [Task]
Based on comprehensive analysis, decide how to update the KB.

## [Input: Success Sample - Pre-Validated]
- **Stage Transition**: {prev_stage} → {curr_stage} (Value: {transition_config['value_level']})
- **Confidence Score**: {final_confidence:.2f}
- **Raw Error**: {raw_error_str}
- **Expert Diagnosis**: {diagnosis}
- **Expert Classification**: {expert_category}
- **Action Taken**: {expert_action}
- **Effective Fix**: {strategy}

## [Code Audit Summary]
{audit_summary if audit_summary else 'No code audit performed'}

## [Current KB Index]
{kb_context if kb_context else 'Empty KB'}

## [Decision Logic - Enhanced]
1. **MERGE**: If error is variation of existing rule (same ROOT CAUSE pattern)
2. **NEW**: If fundamentally new pattern not covered
3. **SKIP**: If trivial, noise, or already perfectly covered

## [Quality Requirements for {prev_stage}→{curr_stage}]
- Value Level: {transition_config['value_level']}
- Risk Level: {transition_config['risk_level']}
- Notes: {transition_config['notes']}

**For correctness→success**: features/reason/fix MUST be PRECISELY matched
**For compile→correctness**: Be CONSERVATIVE, only add if diagnosis is CLEARLY correct

## [Output Requirements]
- **Language**: Chinese for rule content
- **Format**: JSON ONLY
- **CRITICAL**: If action is "MERGE", the `target_title` MUST match the existing title in [Current KB Index] EXACTLY (character for character), otherwise the merge will fail.
- **IMPORTANT**: The KB uses a FLAT structure with exactly 5 fields: title, feature, reason, fix, type. Do NOT include any nested objects like "metadata".

## [JSON Schema - FLAT STRUCTURE]
{{
    "action": "MERGE" | "NEW" | "SKIP",
    "target_title": "Existing Rule Title (Only if MERGE, must match exactly)",
    "reason": "Why you chose this action",
    "content": {{
        "title": "Standardized Chinese Title (中英文混合，如: 算子注册接口完整性缺失 (Missing Operator Registration Interface Integrity))",
        "feature": "Error signature patterns (generalized, in Chinese)",
        "reason": "Deep architectural explanation (in Chinese)",
        "fix": "Universal coding guideline (in Chinese)",
        "type": "{expert_category}"
    }}
}}

Note: The "content" object must contain EXACTLY these 5 fields: title, feature, reason, fix, type.
Do NOT add any additional fields like metadata, confidence, performance_notes, etc.
"""
        response, _ = self.llm.get_response(prompt, temperature=0.2)
        try:
            return parse_json(response)
        except:
            print("    [Warning] Failed to parse KB entry, skipping")
            return None

    # =====================================================================
    # [修改点 2] 简化 _apply_decision 方法，移除 metadata 处理逻辑
    # 原代码试图处理 metadata 字段，现改为只处理5个扁平字段
    # =====================================================================
    def _apply_decision(self, decision: Dict, current_rules: List[Dict], rule_map: Dict):
        """应用决策到知识库（扁平结构版本）"""
        action = decision.get("action")
        
        if action == "NEW":
            new_rule = decision.get("content")
            if new_rule and new_rule.get("title") not in rule_map:
                print(f"  [Action: NEW] + {new_rule.get('title')}")
                # [修改] 确保只保留5个扁平字段，移除任何多余字段
                clean_rule = {
                    "title": new_rule.get("title", ""),
                    "feature": new_rule.get("feature", ""),
                    "reason": new_rule.get("reason", ""),
                    "fix": new_rule.get("fix", ""),
                    "type": new_rule.get("type", "OTHER")
                }
                current_rules.append(clean_rule)
                rule_map[clean_rule['title']] = clean_rule
            else:
                print(f"  [Action: NEW] Skipped (Title collision or empty)")

        elif action == "MERGE":
            target_title = decision.get("target_title")
            updated_content = decision.get("content")
            if target_title and target_title in rule_map:
                print(f"  [Action: MERGE] Updating '{target_title}'...")
                # [修改] 只更新5个扁平字段，保持标题不变
                existing_rule = rule_map[target_title]
                if updated_content.get("feature"):
                    existing_rule["feature"] = updated_content["feature"]
                if updated_content.get("reason"):
                    existing_rule["reason"] = updated_content["reason"]
                if updated_content.get("fix"):
                    existing_rule["fix"] = updated_content["fix"]
                if updated_content.get("type"):
                    existing_rule["type"] = updated_content["type"]
                # title 保持不变
            else:
                print(f"  [Action: MERGE] Target '{target_title}' not found, treating as SKIP.")

        elif action == "SKIP":
            reason = decision.get('reason', 'No reason provided')
            print(f"  [Action: SKIP] {reason}")

    def _summarize_code(self, code: str, max_lines: int = 300) -> str:
        """智能代码摘要 - 保留关键部分"""
        if not code:
            return "// No code provided"
        
        lines = code.split('\n')
        if len(lines) <= max_lines:
            return code
        
        # 保留头部（包含 includes 和类定义）
        header_lines = lines[:30]
        
        # 保留关键函数（Init, Process, Compute 等）
        key_patterns = ['Init(', 'Process(', 'Compute', 'CopyIn', 'CopyOut', 'extern "C"']
        key_sections = []
        
        i = 30
        while i < len(lines) and len(key_sections) < max_lines - 30:
            line = lines[i]
            if any(pattern in line for pattern in key_patterns):
                # 提取这个函数的前20行
                section = lines[i:min(i+20, len(lines))]
                key_sections.extend(section)
                key_sections.append("    // ... (truncated)")
                i += 20
            else:
                i += 1
        
        # 保留尾部
        tail_lines = lines[-10:]
        
        result_lines = (
            header_lines + 
            ["\n// ... [Middle sections truncated for brevity] ...\n"] +
            key_sections +
            ["\n// ... [End section] ...\n"] +
            tail_lines
        )
        
        return '\n'.join(result_lines[:max_lines])


# =========================================================================
# CLI 入口
# =========================================================================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Knowledge Learner v2.0")
    parser.add_argument("--kb-path", default="knowledge_base.json", help="Knowledge base file path")
    parser.add_argument("--candidates-dir", default=None, help="Candidates directory")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    
    args = parser.parse_args()
    
    candidates_dir = args.candidates_dir or KNOWLEDGE_CANDIDATES_DIR
    
    learner = KnowledgeLearner(
        kb_path=args.kb_path,
        candidates_dir=candidates_dir
    )
    learner.learn()