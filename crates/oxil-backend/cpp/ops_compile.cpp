#include "bridge.hpp"

#include <mlx/compile.h>
#include <mlx/mlx.h>

#include <stdexcept>
#include <utility>

namespace oxil::bridge {

namespace mx = mlx::core;

std::unique_ptr<MlxArrayList> mlx_list_new() {
  return std::make_unique<MlxArrayList>();
}

void mlx_list_push(MlxArrayList& list, const MlxArray& arr) {
  list.items.push_back(arr.inner);
}

bool mlx_array_is_donatable(const MlxArray& arr) {
  return arr.inner.is_donatable();
}

std::size_t mlx_list_len(const MlxArrayList& list) {
  return list.items.size();
}

std::unique_ptr<MlxArray> mlx_list_clone(const MlxArrayList& list, std::size_t idx) {
  if (idx >= list.items.size()) {
    throw std::out_of_range("mlx_list_clone index out of range");
  }
  return std::make_unique<MlxArray>(list.items[idx]);
}

std::unique_ptr<MlxArray> mlx_list_take(MlxArrayList& list, std::size_t idx) {
  if (idx >= list.items.size()) {
    throw std::out_of_range("mlx_list_take index out of range");
  }
  return std::make_unique<MlxArray>(std::move(list.items[idx]));
}

std::unique_ptr<MlxCompiled> mlx_compile(
    rust::Fn<std::unique_ptr<MlxArrayList>(std::size_t, const MlxArrayList&)> f,
    std::size_t ctx) {
  auto fn = mx::compile(
      [f, ctx](const std::vector<mx::array>& inputs) -> std::vector<mx::array> {
        MlxArrayList in_list;
        in_list.items = inputs;
        std::unique_ptr<MlxArrayList> out = f(ctx, in_list);
        if (!out) {
          return {};
        }
        return out->items;
      });
  auto out = std::make_unique<MlxCompiled>();
  out->fn = std::move(fn);
  return out;
}

std::unique_ptr<MlxArrayList> mlx_compiled_call(
    const MlxCompiled& compiled,
    const MlxArrayList& inputs) {
  std::vector<mx::array> outs = compiled.fn(inputs.items);
  auto out = std::make_unique<MlxArrayList>();
  out->items = std::move(outs);
  return out;
}

}  // namespace oxil::bridge
