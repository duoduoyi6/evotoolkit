import json
import os

# 将你的 知识库.md 内容完整映射为 Python List
# 保持了原有的 Markdown 格式（如加粗、换行、代码块），以便 LLM 能读取到完整的上下文

initial_rules = [
    {
        "title": "头文件污染 (Header Poisoning)",
        "feature": "报错涉及 `/usr/include/c++`, `std::`, `noinline`, `shared_ptr` 等标准库内容，或 Host 端专用头文件。",
        "reason": "Kernel 代码运行在 Device 侧，严禁包含 Host 侧头文件或 C++ 标准库 (STL)。**特别注意**: 自动生成的 `xxx_tiling.h` 往往包含标准库，**绝对不能**在 Kernel 中引用。",
        "fix": "**彻底清洗头文件**，**删除**所有 `#include \"xxx_tiling.h\"` 和标准库 include。Kernel **仅需** `#include \"kernel_operator.h\"`。Tiling 结构体应在 Kernel 内手写定义或使用裸指针强转。\n     - 严禁包含 `_tiling.h` 结尾的文件。\n     - 严禁包含 `<vector>`, `<cmath>` 等标准库",
        "type": "REMOVE_HEADER"
    },
    {
        "title": "类型定义冲突 (Redefinition Trap)",
        "feature": "`error: redefinition of 'StructName'` 或 `previous definition is here` 或类似的类型重定义错误。",
        "reason": "自动构建流程往往会在公共头文件中生成 Tiling 结构体，而 Kernel 代码中又手写了一份同名定义，导致冲突。",
        "fix": "**\"裸指针强转法\" (Raw Pointer Casting)**。\n     - 彻底删除 Kernel 内部冲突的结构体定义。\n     - 直接将入口函数的 `tiling` 指针强转为基础类型指针数组 (如 `int32_t*`)。\n     - **关键警告**: 强转时必须遵守 **规则 7** (地址空间修饰符)。且需要确保和Host 端 Tiling 结构体成员 数据 类型保持一致。",
        "type": "USE_RAW_POINTER"
    },
    {
        "title": "UB 显存溢出 (UB Overflow / Memory OOB)",
        "feature": "运行时报错 `EZ9999`, `Aicore kernel execution failed`, `vector core exception`，或编译时/运行时提示 `AllocTensor` 失败。",
        "reason": "Host 端传入的 Tiling 参数过大，导致 Kernel 在 `Init` 阶段尝试申请超过 Unified Buffer (UB) 物理限制的内存。",
        "fix": "**实施防御性编程与钳位**。在 Kernel 初始化 (`Init`) 阶段，必须检查输入参数的合理性。根据数据类型大小，对单次搬运的数据量进行 `min()` 钳位限制，确保 `Double Buffer * TileSize` 的总和严格小于硬件 UB 上限，视硬件而定。",
        "type": "CLAMP_TILE_SIZE"
    },
    {
        "title": "宏定义陷阱 (Macro & Implicit Variables)",
        "feature": "涉及 `GET_TILING_DATA` 等宏时，报错 `undeclared identifier`，且变量名看起来很陌生或拼写相似。",
        "reason": "Ascend C 的辅助宏通常会**隐式声明**变量。例如，宏的第一个参数往往就是它内部生成的变量名。如果用户代码中使用的变量名与宏参数不一致（例如大小写不匹配），就会导致未声明错误。",
        "fix": "- **核对变量名**: 严格检查宏调用处的参数名与后续代码中使用的变量名是否完全一致。\n     - **解耦依赖**: 遇到此类宏报错，建议直接弃用宏，转而使用 **规则7** 中的指针强转方式获取参数。",
        "type": "FIX_SYNTAX"
    },
    {
        "title": "逻辑死锁/超时 (Logic Deadlock/Timeout)",
        "feature": "运行时报错 `AclrtSynchronizeDeviceWithTimeout`, `507034`, 或程序长时间卡住无输出，或输出全 0/错误值。",
        "reason": "- **边界条件失效**: 当总数据量小于一个 Tile 时，强制开启流水线或多核会导致索引计算越界。\n     - **同步原语缺失**: 在 MTE (搬运) 和 Vector (计算) 之间缺少必要的队列 `EnQue`/`DeQue` 操作，破坏了流水线依赖。",
        "fix": "- 检查尾块处理逻辑，必须使用 `min(tileLength, remaining)` 计算当前块大小。\n     - 审查队列管理，确保所有的 `Alloc` 都有对应的 `Free`，所有的 `EnQue` 都有对应的 `DeQue`。",
        "type": "FIX_LOGIC"
    },
    {
        "title": "编译器语法严格性 (Compiler Syntax Strictness)",
        "feature": "`illegal initializer`, `expected expression`, 或在变量声明行报错。",
        "reason": "Device 侧编译器 (CCE) 对 C++ 标准的支持比 Host 侧更严格。不支持某些复杂的初始化列表、类内直接赋值或动态类型的自动推导。",
        "fix": "**简化语法**。将变量的声明与赋值拆分为两行；避免使用复杂的 C++11/14 初始化特性；删除未使用的变量。\n     - 错误示范: `uint32_t n = AscendC::GetBlockNum();`\n     - 正确示范: `uint32_t n; n = AscendC::GetBlockNum();`\n     - 另外：删除未使用的变量以减少干扰。",
        "type": "FIX_SYNTAX"
    },
    {
        "title": "地址空间修饰符不匹配 (Address Space Qualifier Mismatch)",
        "feature": "`reinterpret_cast` 报错，提示无法从 `__gm__ uint8_t*` 转换为 `int32_t*` (缺失修饰符)，或者其他数据类型指针的转换。",
        "reason": "在 Ascend C 中，Global Memory 的指针必须带有 `__gm__` 属性。普通的 C++ 指针强转会丢失此属性，被编译器拦截。",
        "fix": "**显式添加修饰符**。在进行指针强转时，目标类型必须显式包含 `__gm__` 关键字。\n     - 正确示例: `auto ptr = reinterpret_cast<__gm__ int32_t*>(tiling_addr);`",
        "type": "FIX_POINTER_CAST"
    },
    {
        "title": "API 版本混淆 (API Version Mismatch)",
        "feature": "报错 `undeclared identifier 'Position'` 或 `no matching function`。",
        "reason": "代码混用了旧版 TBE/Tik 的枚举或 API（如 `Position::VECIN`），而当前环境为 Ascend C（应为 `TPosition::VECIN`）。或者 API 参数签名与当前 CANN 版本不符。",
        "fix": "**查阅文档并替换**。根据当前 CANN 版本的官方文档，替换过时的枚举名称和 API 调用方式。",
        "type": "FIX_API"
    }
]

if __name__ == "__main__":
    # 确保输出路径正确，这里默认生成在当前目录下
    output_path = "knowledge_base.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(initial_rules, f, indent=2, ensure_ascii=False)

    print(f"✅ knowledge_base.json 已成功生成，包含 {len(initial_rules)} 条完整规则！")