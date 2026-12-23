// SPDX-License-Identifier: MPL-2.0

#pragma once
#include "unittest_functionspace_fields.hpp"

namespace iganet::unittests {
template <class Space, std::size_t D>
void checkOptimized(Space &space, const Options<real_t> &options) {
  constexpr auto interior = functionspace::interior;
  assignFields(space);
  auto xi = perComponent<Space>(evaluationPoints<D>(options));
  auto component = []<std::size_t I>(const auto &data) -> decltype(auto) {
    if constexpr (Space::nspaces() == 1)
      return (data);
    else
      return std::get<I>(data);
  };
  if constexpr (Space::nspaces() == 1) {
    for (auto &coord : xi)
      coord = coord.narrow(0, 0, 6).view({2, 3});
  } else {
    forEachIndex<Space::nspaces()>([&]<std::size_t I>() {
      for (auto &coord : std::get<I>(xi))
        coord = coord.narrow(0, 0, 6 - I).view({1, 6 - I});
    });
  }
  auto knots = space.find_knot_indices(xi);
  auto indices = space.find_coeff_indices(knots);
  auto optimized = space.template find_coeff_indices<interior, true>(knots);
  auto check = [&]<deriv Order>(auto expected) {
    auto compare = [&](const auto &result) {
      forEachIndex<Space::nspaces()>([&]<std::size_t I>() {
        SCOPED_TRACE(::testing::Message()
                     << "component " << I << ", derivative "
                     << static_cast<int>(Order));
        expectField(*component.template operator()<I>(result)[0],
                    expected(I, component.template operator()<I>(xi)));
      });
    };
    compare(space.template eval<interior, Order>(xi, knots, indices));
    compare(space.template eval<interior, Order, true>(xi));
    compare(space.template eval<interior, Order, true>(xi, knots));
    compare(space.template eval<interior, Order, true>(xi, knots, optimized));
    auto basis = space.template eval_basfunc<interior, Order>(xi, knots);
    if constexpr (Space::nspaces() == 1)
      compare(space.eval_from_precomputed(basis, indices, xi[0].numel(),
                                          xi[0].sizes()));
    else
      compare(space.eval_from_precomputed(basis, indices, xi));
  };
  check.template operator()<deriv::func>(
      [](auto i, const auto &x) { return field(i, x); });
  check.template operator()<axes[D - 1]>(
      [](auto i, const auto &x) { return partial(i, D - 1, x); });
  if constexpr (D > 1)
    check.template operator()<deriv::dx + deriv::dy>([](auto i, const auto &x) {
      return torch::full_like(x[0], static_cast<real_t>(i + 1));
    });
}
} // namespace iganet::unittests
