# Copyright (c) 2025 Sun Yansong
# Licensed under the MIT License

"""
测试: Iterative Debug Loop (独立调试循环)

目的:
    读取 output/test 目录下的现有代码(可能包含错误)，
    直接启动 DebugLoop 进行 "编译-报错-修复" 的闭环测试。
    最终统一存储到 debug_fixed_{name} 目录中。
架构说明:
    这是 "Generation + Debug" 一体化过程中的 [Debug 阶段]。
    在此阶段，我们赋予 Planner 一个"宏观预算" (Macro Budget)，
    允许它在 budget 范围内自由进行多步规划、执行、审计和纠偏。

变量说明:
    planner_macro_budget (即 max_debug_iterations):
        代表 Planner 可以执行的宏观动作总数 (Step + Sub-step)。
        建议设置为 15-20，足以覆盖复杂的 "Joint Fix -> Kernel Fix -> Tiling Fix" 及其多次修正。

        注意：这不再是"编译次数限制"。现在的确切含义就是 Planner 的“行动点数 (Action Points)
        (Micro Budget 即编译次数限制，由 Planner 在每个 Step 中动态指定，通常为 3-5 次，不消耗宏观预算)

用法:
    python 8_iter_debug.py --name softmax --ref ./test_cases/softmax.py
"""

import sys
import re
import argparse
from pathlib import Path

# 添加 src 路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "src"))

from _config import (
    get_llm, get_test_config, load_python_ref, ensure_output_dir, get_knowledge_base
)

from evotoolkit.task.cann_init import CANNInitTask, CANNIniterInterface
from evotoolkit.evo_method.cann_initer import CANNIniterConfig
from evotoolkit.evo_method.cann_initer.run_state_dict import CANNIniterRunStateDict
from evotoolkit.evo_method.cann_initer.phases.debug_loop import DebugLoop


def extract_tiling_filename_from_operator(operator_src: str) -> str:
    """
    [Fix] 从 op_host.cpp 中提取实际 include 的 tiling 头文件名。
    (保留此函数用于日志辅助，但保存时将强制使用自定义命名)
    """
    if not operator_src:
        return "tiling.h"
    
    match = re.search(r'#include\s+"([^"]*tiling[^"]*\.h)"', operator_src, re.IGNORECASE)
    if match:
        return match.group(1)
    
    return "tiling.h"


def load_broken_code_from_test_dir(op_name: str) -> dict:
    """
    [Unified] 统一从 agent/output/test 目录加载代码。
    
    Args:
        op_name: 算子名称，用于优先匹配 {op_name}_custom_tiling.h
    """
    # 强制指定读取 output/test 目录
    impl_dir = ensure_output_dir("test")
    print(f"[Info] Loading broken code from: {impl_dir}")

    code = {
        "kernel_src": None,
        "tiling_src": None,
        "operator_src": None,
        "pybind_src": None,
    }

    # 构造目标 tiling 文件名
    target_custom_tiling = f"{op_name}_custom_tiling.h"

    # 文件名映射表 (优先匹配目标文件名)
    file_mapping = {
        "kernel_src": ["kernel_src.cpp", "op_kernel.cpp"],
        # [Mod 1] 将 {op_name}_custom_tiling.h 放第一位
        "tiling_src": [target_custom_tiling, "host_tiling_src.h", "tiling.h", "tiling.txt"], 
        "operator_src": ["host_operator_src.cpp", "op_host.cpp"],
        "pybind_src": ["python_bind_src.cpp", "pybind_src.cpp"]
    }
    
    # 补充搜索其他可能存在的 *_tiling.h 模式
    tiling_patterns = list(impl_dir.glob("*_tiling.h")) + list(impl_dir.glob("*_custom_tiling.h"))
    if tiling_patterns:
        # 添加其他找到的文件到列表中（排在指定文件名之后）
        detected_names = [p.name for p in tiling_patterns if p.name != target_custom_tiling]
        file_mapping["tiling_src"].extend(detected_names)

    for key, filenames in file_mapping.items():
        found = False
        for fname in filenames:
            file_path = impl_dir / fname
            if file_path.exists():
                content = file_path.read_text(encoding='utf-8')
                code[key] = content
                print(f"  - Loaded {key:<15} from {fname} ({len(content)} chars)")
                found = True
                break
        if not found:
            print(f"  [WARN] Missing file for {key} (checked: {filenames})")

    return code


def main():
    max_debug_iterations = 8
    parser = argparse.ArgumentParser(description="Run Debug Loop independently")

    # 基础参数
    parser.add_argument("--npu", default="Ascend910B2", help="NPU type")
    parser.add_argument("--use-rag", action="store_true", default=True, help="Enable RAG")

    # 关键参数
    parser.add_argument("--name", type=str, required=True, help="Operator name (e.g., softmax)")
    parser.add_argument("--ref", type=str, required=True, help="Path to python reference file")

    parser.add_argument("test_case", nargs="?", default="easy", help="Config template (easy/medium/hard)")

    args = parser.parse_args()

    target_output_suffix = args.name
    op_name = args.name

    # 统一输出目录: agent/output/debug_fixed_{op_name}
    final_output_dir_path = ensure_output_dir(f"debug_fixed_{target_output_suffix}")

    # 加载 Reference
    ref_path = Path(args.ref)
    if not ref_path.exists():
        print(f"[Error] Reference file not found: {ref_path}")
        return
    python_ref = ref_path.read_text(encoding='utf-8')
    print(f"[Config] Using custom reference: {ref_path}")

    print("=" * 60)
    print(f"Iterative Debug Test - Target: {op_name}")
    print(f"Input Dir:  output/test")
    print(f"Output Dir: output/debug_fixed_{target_output_suffix} (Unified)")
    print("=" * 60)

    # 2. 从 output/test 加载代码
    # [Mod] 传入 op_name 以便优先匹配 average_pooling2d_custom_tiling.h
    code_dict = load_broken_code_from_test_dir(op_name)

    if not code_dict["kernel_src"]:
        print("\n[Error] Cannot start debug: kernel_src is missing in 'output/test'!")
        return

    # 3. 初始化组件
    print("\n[1] Initializing Agent Components...")
    task = CANNInitTask(
        data={
            "op_name": op_name,
            "npu_type": args.npu,
            "python_reference": python_ref,
        },
        fake_mode=False
    )

    llm = get_llm()
    interface = CANNIniterInterface()

    kb = None
    if args.use_rag:
        print("[Config] RAG Enabled: Loading Knowledge Base...")
        kb = get_knowledge_base()
    else:
        print("[Config] RAG Disabled.")

    config = CANNIniterConfig(
        task=task,
        interface=interface,
        output_path=str(final_output_dir_path),
        running_llm=llm,
        knowledge_base=kb,
        verbose=True,
        max_debug_iterations=max_debug_iterations
    )

    # 4. 初始化状态字典
    run_state_dict = CANNIniterRunStateDict()
    run_state_dict.op_name = op_name
    run_state_dict.kernel_src = code_dict.get("kernel_src")
    run_state_dict.tiling_src = code_dict.get("tiling_src")
    run_state_dict.operator_src = code_dict.get("operator_src")
    run_state_dict.pybind_src = code_dict.get("pybind_src")

    # 5. 启动 Debug Loop
    print("\n[2] Starting Debug Loop...")
    print("-" * 60)

    debugger = DebugLoop(config, run_state_dict)
    result = debugger.run(python_ref)

    # 6. 结果保存
    print("\n" + "=" * 60)
    print("Debug Result Summary")
    print("=" * 60)
    print(f"Success: {result['success']}")
    print(f"All artifacts (prompts & code) saved to: {final_output_dir_path}")

    # 保存最终代码 (覆盖写入)
    final_code = result["code"]
    
    if final_code.get("kernel_src"):
        kernel_src_path = final_output_dir_path / "op_kernel.cpp"
        kernel_src_path.write_text(final_code["kernel_src"], encoding='utf-8')
        print(f"[Info] Saved kernel file as: {kernel_src_path.name}")

    
    if final_code.get("host_tiling_src"):
        # 强制使用 {op_name}_custom_tiling.h 命名
        target_tiling_name = f"{op_name}_custom_tiling.h"
        tiling_path = final_output_dir_path / target_tiling_name
        
        tiling_path.write_text(final_code["host_tiling_src"], encoding='utf-8')
        print(f"[Info] Saved tiling file as: {target_tiling_name}")

    
    if final_code.get("host_operator_src"):
        # 保存 host operator
        op_host_path = final_output_dir_path / "op_host.cpp"
        host_content = final_code["host_operator_src"]
        
        # [Optional Auto-Fix] 为了保证一致性，可选：自动将 op_host 中的 include 修改为新文件名
        # 如果不需要自动修改源码，可注释掉下面这两行
        # target_tiling_name = f"{op_name}_custom_tiling.h"
        # host_content = re.sub(r'#include\s+"[^"]*tiling[^"]*\.h"', f'#include "{target_tiling_name}"', host_content)

        op_host_path.write_text(host_content, encoding='utf-8')
        print(f"[Info] Saved host file as: {op_host_path.name}")

    
    if final_code.get("python_bind_src"):
        python_bind_path = final_output_dir_path / "pybind_src.cpp"
        python_bind_path.write_text(final_code["python_bind_src"], encoding='utf-8')
        print(f"[Info] Saved pybind file as: {python_bind_path.name}")


if __name__ == "__main__":
    main()