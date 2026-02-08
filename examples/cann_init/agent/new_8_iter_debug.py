# Copyright (c) 2025 Sun Yansong
# Licensed under the MIT License

"""
测试: Iterative Debug Loop (大循环套小循环版)

策略:
    Outer Loop (30次): 每次都是一次全新的尝试，从原始的 broken code 开始。
    Inner Loop (3次):  在单次尝试中，允许 LLM 进行 3 轮 "编译-报错-修复"。

目的:
    利用 LLM 的随机性 (Temperature)，通过多次独立尝试来寻找修复路径，
    避免在错误的修复方向上死磕。

用法:
    python 8_iter_debug.py [easy|medium|hard]
"""

import sys
import argparse
import shutil
from pathlib import Path

# 添加 src 路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "src"))

from _config import (
    get_llm, get_test_config, load_python_ref, ensure_output_dir, get_knowledge_base
)

from evotoolkit.task.cann_init import CANNInitTask, CANNIniterInterface
from evotoolkit.evo_method.cann_initer import CANNIniterConfig
from evotoolkit.evo_method.cann_initer.run_state_dict import CANNIniterRunStateDict
# 引入 DebugLoop
from evotoolkit.evo_method.cann_initer.phases.debug_loop import DebugLoop


def load_broken_code(test_case: str) -> dict:
    """
    从 impl_{test_case}/ 目录加载代码。
    """
    impl_dir = ensure_output_dir(f"impl_{test_case}")
    # print(f"[Info] Loading code from: {impl_dir}") # 减少日志干扰

    code = {
        "kernel_src": None,
        "tiling_src": None,
        "operator_src": None,
        "pybind_src": None,
    }

    # 映射关系
    file_mapping = {
        "kernel_src": ["kernel_src.cpp", "op_kernel.cpp"],
        "tiling_src": ["host_tiling_src.h", "tiling.h"],
        "operator_src": ["host_operator_src.cpp", "op_host.cpp"],
        "pybind_src": ["python_bind_src.cpp", "pybind_src.cpp"]
    }

    for key, filenames in file_mapping.items():
        found = False
        for fname in filenames:
            file_path = impl_dir / fname
            if file_path.exists():
                code[key] = file_path.read_text()
                found = True
                break
    return code


def main():
    parser = argparse.ArgumentParser(description="Run Nested Debug Loop")
    parser.add_argument("test_case", nargs="?", default="easy",
                        choices=["easy", "medium", "hard"])
    parser.add_argument("--npu", default="Ascend910B2")
    args = parser.parse_args()

    # 配置参数
    MAX_OUTER_ATTEMPTS = 10  # 大循环：尝试多少次独立的修复
    MAX_INNER_DEBUG = 3      # 小循环：每次尝试中允许 debug 多少轮

    # 1. 准备基础数据
    config_info = get_test_config(args.test_case)
    python_ref = load_python_ref(args.test_case)
    op_name = config_info["op_name"]

    print("=" * 60)
    print(f"Nested Iterative Debug - {op_name}")
    print(f"Strategy: {MAX_OUTER_ATTEMPTS} Attempts x {MAX_INNER_DEBUG} Debug Rounds")
    print("=" * 60)

    # 2. 预加载原始坏代码 (作为每次重置的种子)
    original_code = load_broken_code(args.test_case)
    if not original_code["kernel_src"]:
        print("\n[Error] Cannot start: kernel_src is missing in source folder!")
        return

    # 初始化通用组件
    llm = get_llm()
    interface = CANNIniterInterface()
    task = CANNInitTask(
        data={"op_name": op_name, "npu_type": args.npu, "python_reference": python_ref},
        fake_mode=False
    )

    # 3. 开始大循环 (Outer Loop)
    success_flag = False
    
    for attempt in range(1, MAX_OUTER_ATTEMPTS + 1):
        print(f"\n" + "#" * 40)
        print(f"🚀 Outer Loop: Attempt {attempt} / {MAX_OUTER_ATTEMPTS}")
        print("#" * 40)

        # 3.1 为每次尝试创建独立的输出目录
        current_output_dir = ensure_output_dir(f"debug_attempts/{args.test_case}/try_{attempt:02d}")
        kb = get_knowledge_base()
        # 3.2 配置 Config (设置小循环次数)
        config = CANNIniterConfig(
            task=task,
            interface=interface,
            output_path=str(current_output_dir), 
            running_llm=llm,
            knowledge_base = kb,   # 查库
            # knowledge_base=None, # 暂时不查库，纯靠 LLM 修复能力
            verbose=True,
            max_debug_iterations=MAX_INNER_DEBUG  # <--- 这里控制小循环 3 次
        )

        # 3.3 重置状态 (使用原始坏代码)
        run_state_dict = CANNIniterRunStateDict()
        run_state_dict.op_name = op_name
        run_state_dict.kernel_src = original_code.get("kernel_src")
        run_state_dict.tiling_src = original_code.get("tiling_src")
        run_state_dict.operator_src = original_code.get("operator_src")
        run_state_dict.pybind_src = original_code.get("pybind_src")

        # 3.4 运行 Debug Loop
        debugger = DebugLoop(config, run_state_dict)
        result = debugger.run(python_ref)

        # 3.5 检查结果
        if result['success']:
            print(f"\n🎉 [SUCCESS] Found working solution at Attempt {attempt}!")
            success_flag = True
            
            # 将成功的代码复制到一个显眼的 final 目录
            final_dir = ensure_output_dir(f"debug_fixed_{args.test_case}_FINAL")
            save_code_to_disk(result["code"], final_dir)
            print(f"✅ Final verified code saved to: {final_dir}")
            
            # 成功了就直接退出大循环
            break
        else:
            print(f"\n❌ [FAIL] Attempt {attempt} failed after {MAX_INNER_DEBUG} rounds.")
            print(f"   Log saved to: {current_output_dir}")

    if not success_flag:
        print("\n" + "=" * 60)
        print(f"❌ All {MAX_OUTER_ATTEMPTS} attempts failed.")
        print("Suggestion: Check the initial kernel logic or increase LLM capability.")
        print("=" * 60)

def save_code_to_disk(code_dict, output_dir):
    """辅助函数：保存代码"""
    if code_dict.get("kernel_src"):
        (output_dir / "op_kernel.cpp").write_text(code_dict["kernel_src"])
    if code_dict.get("host_tiling_src"):
        (output_dir / "tiling.h").write_text(code_dict["host_tiling_src"])
    if code_dict.get("host_operator_src"):
        (output_dir / "op_host.cpp").write_text(code_dict["host_operator_src"])
    if code_dict.get("python_bind_src"):
        (output_dir / "pybind_src.cpp").write_text(code_dict["python_bind_src"])

if __name__ == "__main__":
    main()