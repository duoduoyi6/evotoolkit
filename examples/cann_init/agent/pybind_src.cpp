#include <torch/library.h>
#include <torch/csrc/autograd/custom_function.h>
#include "pytorch_npu_helper.hpp"
#include <torch/extension.h>

at::Tensor softmax_custom_impl_npu(const at::Tensor& x) {
    auto output_shape = x.sizes();

    at::Tensor result = at::empty(output_shape, x.options());
    EXEC_NPU_CMD(aclnnSoftmaxCustom, x, result);
    return result;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("softmax_custom", &softmax_custom_impl_npu, "softmax operator");
}
