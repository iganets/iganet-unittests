// SPDX-License-Identifier: MPL-2.0

#pragma once

#include "unittest_functionspace.hpp"

#include <array>
#include <tuple>
#include <utility>

namespace iganet::unittests {
using iganet::functionspace::interior;

template <std::size_t N, class F> void forEachIndex(F f) {
  [&]<std::size_t... I>(std::index_sequence<I...>) {
    (f.template operator()<I>(), ...);
  }(std::make_index_sequence<N>{});
}

// Scalar spaces take one array. Product spaces take one array per component.
template <class Space, class T> auto perComponent(const T &arg) {
  if constexpr (Space::nspaces() == 1)
    return arg;
  else
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
      return std::make_tuple((static_cast<void>(I), arg)...);
    }(std::make_index_sequence<Space::nspaces()>{});
}

template <std::size_t D> auto evaluationPoints(const Options<real_t> &options) {
  using namespace literals;
  utils::TensorArray<D> points;
  points[0] = torch::tensor({0.0_r, 0.1_r, 0.2_r, 0.5_r, 0.75_r, 0.9_r, 1.0_r},
                            options);
  if constexpr (D >= 2)
    points[1] = torch::tensor(
        {1.0_r, 0.2_r, 0.1_r, 0.5_r, 0.9_r, 0.75_r, 0.0_r}, options);
  if constexpr (D >= 3)
    points[2] = torch::tensor(
        {0.2_r, 0.5_r, 0.75_r, 0.9_r, 1.0_r, 0.0_r, 0.1_r}, options);
  if constexpr (D >= 4)
    points[3] = torch::tensor({0.1_r, 0.1_r, 0.2_r, 0.3_r, 0.3_r, 0.0_r, 0.1_r},
                              options);
  return points;
}

constexpr std::array axes{deriv::dx, deriv::dy, deriv::dz, deriv::dt};

template <std::size_t D, class F> void mixedDerivatives(F check) {
  forEachIndex<D>([&]<std::size_t I>() {
    forEachIndex<I>([&]<std::size_t J>() {
      check.template operator()<axes[J] + axes[I]>();
    });
  });
}

template <class Block>
void expectEqual(const Block &actual, const Block &expected) {
  ASSERT_EQ(actual.entries(), expected.entries());
  for (std::size_t i = 0; i < expected.entries(); ++i) {
    SCOPED_TRACE(::testing::Message() << "entry " << i);
    EXPECT_TRUE(torch::equal(*actual[i], *expected[i]));
  }
}

// Each case specifies the space, the grid and independent reference splines
// for both the scalar field and its geometry map.
template <class Case> class Interior : public FunctionSpaceTest {
protected:
  static constexpr std::size_t dimension = Case::counts.size();
  using Space = typename Case::template Space<1>;
  using Geometry = typename Case::template Space<dimension>;
  static constexpr bool scalar = Space::nspaces() == 1;

  Space space{Case::counts, init::greville, options};
  Geometry geometry{Case::counts, init::greville, options};
  decltype(Case::template references<1>(options)) fields =
      Case::template references<1>(options);
  decltype(Case::template references<dimension>(options)) maps =
      Case::template references<dimension>(options);
  utils::TensorArray<dimension> points = evaluationPoints<dimension>(options);
  decltype(perComponent<Space>(points)) xi = perComponent<Space>(points);

  template <class Result, class Reference>
  void compare(const Result &actual, Reference reference) {
    static_assert(std::tuple_size_v<decltype(fields)> == Space::nspaces());
    forEachIndex<Space::nspaces()>([&]<std::size_t I>() {
      SCOPED_TRACE(::testing::Message() << "component " << I);
      auto expected = reference(std::get<I>(fields), std::get<I>(maps), points);
      if constexpr (scalar)
        expectEqual(actual, expected);
      else
        expectEqual(std::get<I>(actual), expected);
    });
  }

  template <deriv Order, class Result> void checkValue(const Result &actual) {
    SCOPED_TRACE(::testing::Message()
                 << "derivative " << static_cast<int>(Order));
    compare(actual, [](auto &spline, auto &, const auto &x) {
      return spline.template eval<Order>(x);
    });
  }

  template <deriv Order> void direct() {
    checkValue<Order>(space.template eval<interior, Order>(xi));
  }
};

TYPED_TEST_SUITE_P(Interior);

TYPED_TEST_P(Interior, Evaluation) { this->template direct<deriv::func>(); }

TYPED_TEST_P(Interior, FirstDerivatives) {
  forEachIndex<TestFixture::dimension>(
      [&]<std::size_t I>() { this->template direct<axes[I]>(); });
}

TYPED_TEST_P(Interior, SecondDerivatives) {
  forEachIndex<TestFixture::dimension>(
      [&]<std::size_t I>() { this->template direct<axes[I] ^ 2>(); });
  mixedDerivatives<TestFixture::dimension>(
      [&]<deriv Order>() { this->template direct<Order>(); });
}

TYPED_TEST_P(Interior, PrecomputedEvaluation) {
  using Space = typename TestFixture::Space;
  auto knots = this->space.find_knot_indices(this->xi);
  auto indices = this->space.find_coeff_indices(knots);
  auto count = perComponent<Space>(this->points[0].numel());
  auto sizes = perComponent<Space>(this->points[0].sizes());
  auto check = [&]<deriv Order>() {
    auto basis =
        this->space.template eval_basfunc<interior, Order>(this->xi, knots);
    this->template checkValue<Order>(
        this->space.eval_from_precomputed(basis, indices, count, sizes));
  };
  check.template operator()<deriv::func>();
  forEachIndex<TestFixture::dimension>([&]<std::size_t I>() {
    check.template operator()<axes[I]>();
    check.template operator()<axes[I] ^ 2>();
  });
  mixedDerivatives<TestFixture::dimension>(check);
}

TYPED_TEST_P(Interior, Gradient) {
  auto reference = [](auto &spline, auto &, const auto &x) {
    return spline.grad(x);
  };
  if constexpr (TestFixture::scalar)
    this->compare(this->space.grad(this->xi), reference);
  else
    this->compare(this->space.grad_all(this->xi), reference);
}

TYPED_TEST_P(Interior, PhysicalGradient) {
  auto reference = [](auto &spline, auto &map, const auto &x) {
    return spline.igrad(map, x);
  };
  if constexpr (TestFixture::scalar)
    this->compare(this->space.igrad(this->geometry, this->xi), reference);
  else
    this->compare(this->space.igrad_all(this->geometry, this->xi), reference);
}

TYPED_TEST_P(Interior, Jacobian) {
  auto reference = [](auto &spline, auto &, const auto &x) {
    return spline.jac(x);
  };
  if constexpr (TestFixture::scalar)
    this->compare(this->space.jac(this->xi), reference);
  else
    this->compare(this->space.jac_all(this->xi), reference);
}

TYPED_TEST_P(Interior, PhysicalJacobian) {
  auto reference = [](auto &spline, auto &map, const auto &x) {
    return spline.ijac(map, x);
  };
  if constexpr (TestFixture::scalar)
    this->compare(this->space.ijac(this->geometry, this->xi), reference);
  else
    this->compare(this->space.ijac_all(this->geometry, this->xi), reference);
}

TYPED_TEST_P(Interior, Hessian) {
  auto reference = [](auto &spline, auto &, const auto &x) {
    return spline.hess(x);
  };
  if constexpr (TestFixture::scalar)
    this->compare(this->space.hess(this->xi), reference);
  else
    this->compare(this->space.hess_all(this->xi), reference);
}

TYPED_TEST_P(Interior, PhysicalHessian) {
  auto reference = [](auto &spline, auto &map, const auto &x) {
    return spline.ihess(map, x);
  };
  if constexpr (TestFixture::scalar)
    this->compare(this->space.ihess(this->geometry, this->xi), reference);
  else
    this->compare(this->space.ihess_all(this->geometry, this->xi), reference);
}

REGISTER_TYPED_TEST_SUITE_P(Interior, Evaluation, FirstDerivatives,
                            SecondDerivatives, PrecomputedEvaluation, Gradient,
                            PhysicalGradient, Jacobian, PhysicalJacobian,
                            Hessian, PhysicalHessian);
} // namespace iganet::unittests
