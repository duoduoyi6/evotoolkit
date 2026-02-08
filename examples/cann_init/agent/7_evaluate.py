#!/usr/bin/env python3
# Copyright (c) 2025 Sun Yansong
# Licensed under the MIT License

"""
Agent 生成代码评估测试

使用 Evaluator 验证 Agent 生成的代码:
- 读取 impl_{test_case}/ 目录下的生成文件
- 通过 CANNInitTask 编译和运行测试
- 输出正确性结果

前置条件:
- 运行 3_pybind.py 生成 pybind_src.cpp
- 运行 5_joint_impl.py 生成 tiling.h, op_host.cpp, op_kernel.cpp

用法:
    python 7_evaluate.py [easy|medium|hard]
    python 7_evaluate.py hard --npu Ascend910B2
"""

import sys
import re
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "src"))

from _config import (
    get_test_config, load_python_ref, ensure_output_dir
)

from evotoolkit.task.cann_init import CANNInitTask, CANNSolutionConfig
from evotoolkit.core import Solution


def extract_tiling_filename_from_operator(operator_src: str) -> str:
    """
    [Fix] 从 op_host.cpp 中提取实际 include 的 tiling 头文件名。
    
    LLM 在修复过程中可能将 #include "tiling.h" 改为 
    #include "xxx_custom_tiling.h"，需要动态检测。
    
    Args:
        operator_src: op_host.cpp 的内容
        
    Returns:
        检测到的 tiling 文件名，默认为 "tiling.h"
    """
    if not operator_src:
        return None
    
    # 匹配 #include "xxx_tiling.h" 或 #include "tiling.h"
    match = re.search(r'#include\s+"([^"]*tiling[^"]*\.h)"', operator_src, re.IGNORECASE)
    if match:
        return match.group(1)
    
    return None


def find_tiling_file_in_directory(impl_dir: Path) -> str:
    """
    [Fix] 在目录中搜索 tiling 相关的头文件。
    
    搜索优先级:
    1. *_custom_tiling.h (如 average_pooling2d_custom_tiling.h)
    2. *_tiling.h (如 softmax_tiling.h)
    3. host_tiling_src.h (旧命名)
    4. tiling.h (默认)
    
    Args:
        impl_dir: 实现文件所在目录
        
    Returns:
        找到的 tiling 文件名，如果都没找到返回 None
    """
    # 按优先级搜索
    patterns = [
        "*_custom_tiling.h",
        "*_tiling.h", 
        "host_tiling_src.h",
        "tiling.h"
    ]
    
    for pattern in patterns:
        matches = list(impl_dir.glob(pattern))
        if matches:
            return matches[0].name
    
    return None


def load_generated_code(test_case: str) -> dict:
    """
    从 impl_{test_case}/ 目录加载生成的代码文件。
    
    [Fix] 增加了动态 tiling 文件名检测逻辑：
    1. 首先加载 op_host.cpp
    2. 从其中提取 #include 的 tiling 文件名
    3. 按该文件名加载 tiling 文件
    4. 如果检测失败，fallback 到目录搜索

    Mapping:
    - kernel_src.cpp        -> kernel_src
    - host_tiling_src.h     -> tiling_src (或动态检测的文件名)
    - host_operator_src.cpp -> operator_src
    - python_bind_src.cpp   -> pybind_src

    Returns:
        dict with keys: kernel_src, tiling_src, operator_src, pybind_src
    """
    impl_dir = ensure_output_dir(f"impl_{test_case}")

    code = {
        "kernel_src": None,
        "tiling_src": None,
        "operator_src": None,
        "pybind_src": None,
    }

    # ============================================================
    # Step 1: 加载 kernel_src, operator_src, pybind_src (固定文件名)
    # ============================================================
    
    # kernel_src
    for fname in ["kernel_src.cpp", "op_kernel.cpp"]:
        fpath = impl_dir / fname
        if fpath.exists():
            code["kernel_src"] = fpath.read_text()
            break
    else:
        print(f"[WARN] kernel_src not found")
    
    # operator_src (需要先加载，以便检测 tiling 文件名)
    for fname in ["host_operator_src.cpp", "op_host.cpp"]:
        fpath = impl_dir / fname
        if fpath.exists():
            code["operator_src"] = fpath.read_text()
            if fname != "host_operator_src.cpp":
                print(f"[WARN] Used fallback file for operator_src: {fname}")
            break
    else:
        print(f"[WARN] operator_src not found")
    
    # pybind_src
    for fname in ["python_bind_src.cpp", "pybind_src.cpp"]:
        fpath = impl_dir / fname
        if fpath.exists():
            code["pybind_src"] = fpath.read_text()
            if fname != "python_bind_src.cpp":
                print(f"[WARN] Used fallback file for pybind_src: {fname}")
            break
    else:
        print(f"[WARN] pybind_src not found")

    # ============================================================
    # Step 2: [Fix] 动态检测并加载 tiling_src
    # ============================================================
    
    tiling_filename = None
    
    # 方法1: 从 op_host.cpp 中提取
    if code["operator_src"]:
        tiling_filename = extract_tiling_filename_from_operator(code["operator_src"])
        if tiling_filename:
            print(f"[Info] Detected tiling filename from op_host.cpp: {tiling_filename}")
    
    # 方法2: 如果方法1失败，在目录中搜索
    if not tiling_filename:
        tiling_filename = find_tiling_file_in_directory(impl_dir)
        if tiling_filename:
            print(f"[Info] Found tiling file in directory: {tiling_filename}")
    
    # 方法3: 使用默认的 fallback 列表
    tiling_candidates = []
    if tiling_filename:
        tiling_candidates.append(tiling_filename)
    tiling_candidates.extend(["host_tiling_src.h", "tiling.h"])
    
    # 去重并保持顺序
    seen = set()
    unique_candidates = []
    for f in tiling_candidates:
        if f not in seen:
            seen.add(f)
            unique_candidates.append(f)
    
    # 尝试加载
    for fname in unique_candidates:
        fpath = impl_dir / fname
        if fpath.exists():
            code["tiling_src"] = fpath.read_text()
            if fname != "host_tiling_src.h":
                print(f"[WARN] Used fallback file for tiling_src: {fname}")
            break
    else:
        print(f"[WARN] tiling_src not found (checked: {unique_candidates})")

    return code


def evaluate_full_mode(task, code: dict, output_dir: Path):
    """
    Full LLM mode: kernel + tiling + host + pybind
    必须提供所有组件，不使用默认模板。
    """
    print("\n" + "-" * 50)
    print("Full Mode Evaluation (kernel + tiling + host + pybind)")
    print("-" * 50)

    # Check all required components
    missing = []
    if not code["kernel_src"]:
        missing.append("kernel_src (op_kernel.cpp)")
    if not code["tiling_src"]:
        missing.append("tiling_src (tiling.h)")
    if not code["operator_src"]:
        missing.append("operator_src (op_host.cpp)")
    if not code["pybind_src"]:
        missing.append("pybind_src (pybind_src.cpp)")

    if missing:
        print(f"[ERROR] Missing required files:")
        for m in missing:
            print(f"  - {m}")
        return None

    print(f"  kernel_src: {len(code['kernel_src'])} chars")
    print(f"  tiling_src: {len(code['tiling_src'])} chars")
    print(f"  operator_src: {len(code['operator_src'])} chars")
    print(f"  pybind_src: {len(code['pybind_src'])} chars")

    config = CANNSolutionConfig(
        project_path=str(output_dir / "full_mode"),
        host_tiling_src=code["tiling_src"],
        host_operator_src=code["operator_src"],
        python_bind_src=code["pybind_src"],
    )
    solution = Solution(sol_string=code["kernel_src"], other_info=config.to_dict())

    print("\nEvaluating...")
    result = task.evaluate_solution(solution)

    print(f"  Valid: {result.valid}")
    print(f"  Stage: {result.additional_info.get('stage')}")

    if result.valid:
        runtime = result.additional_info.get('runtime')
        if runtime:
            print(f"  Runtime: {runtime:.4f} ms")
    else:
        error = result.additional_info.get('error', '')
        # Print full error for debugging
        print(f"  Error:\n{error}")

    return result


def main(test_case: str = "hard", npu_type: str = "Ascend910B2"):
    config_info = get_test_config(test_case)
    python_ref = load_python_ref(test_case)
    op_name = config_info["op_name"]

    print("=" * 60)
    print(f"Agent Code Evaluation - {config_info['name']}")
    print("=" * 60)

    # Load generated code
    print("\n[1] Loading generated code...")
    code = load_generated_code(test_case)

    impl_dir = ensure_output_dir(f"impl_{test_case}")
    print(f"    Source: {impl_dir}/")

    for key, val in code.items():
        if val:
            print(f"    - {key}: {len(val)} chars")
        else:
            print(f"    - {key}: (not found)")

    # Create task
    print("\n[2] Creating evaluation task...")
    output_dir = ensure_output_dir(f"eval_{test_case}")
    task = CANNInitTask(
        data={
            "op_name": op_name,
            "npu_type": npu_type,
            "python_reference": python_ref,
        },
        fake_mode=False,
    )
    print(f"    Op: {op_name}")
    print(f"    NPU: {npu_type}")

    # Evaluate (Full mode only)
    print("\n[3] Running evaluation...")
    result = evaluate_full_mode(task, code, output_dir)

    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)

    if result:
        status = 'PASS' if result.valid else 'FAIL'
        print(f"  Result: {status}")
    else:
        print(f"  Result: SKIP (missing files)")

    return result and result.valid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate agent-generated CANN code")
    parser.add_argument("test_case", nargs="?", default="medium",
                       help="Test case to evaluate (e.g., easy, medium, hard, or softmax)")
    parser.add_argument("--npu", default="Ascend910B2",
                       help="NPU type (default: Ascend910B2)")
    args = parser.parse_args()

    main(args.test_case, args.npu)
