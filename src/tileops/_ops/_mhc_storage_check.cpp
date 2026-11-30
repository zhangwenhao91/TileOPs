#include <ATen/core/Tensor.h>
#include <torch/csrc/utils/pybind.h>

#include <array>
#include <cstdint>
#include <limits>

namespace py = pybind11;

namespace {

struct Extent {
    c10::Device device{c10::kCPU};
    std::uintptr_t start{};
    std::uintptr_t end{};
};

bool independent_storage(const py::tuple& inputs, const py::tuple& outputs,
                         const py::type& tensor_type) {
    const auto output_count = outputs.size();
    if (inputs.size() != 3 || (output_count != 1 && output_count != 3)) {
        return false;
    }
    std::array<Extent, 6> extents;
    for (std::size_t i = 0; i < 3 + output_count; ++i) {
        py::handle item = i < 3 ? inputs[i] : outputs[i - 3];
        if (reinterpret_cast<PyObject*>(Py_TYPE(item.ptr())) != tensor_type.ptr()) {
            return false;
        }
        const auto tensor = item.cast<at::Tensor>();
        if (tensor.layout() != c10::kStrided || tensor.is_meta() ||
            tensor.numel() == 0 || !tensor.has_storage()) {
            return false;
        }
        const auto storage = tensor.storage();
        const auto start = reinterpret_cast<std::uintptr_t>(storage.data_ptr().get());
        const auto size = storage.nbytes();
        if (start == 0 || size == 0 || size > std::numeric_limits<std::uintptr_t>::max() - start) {
            return false;
        }
        const auto end = start + size;
        const auto device = tensor.device();
        if (i >= 3) {
            for (std::size_t j = 0; j < i; ++j) {
                const auto& other = extents[j];
                if (device == other.device && start < other.end && other.start < end) {
                    return false;
                }
            }
        }
        extents[i] = {device, start, end};
    }
    return true;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("independent_storage", &independent_storage);
}
