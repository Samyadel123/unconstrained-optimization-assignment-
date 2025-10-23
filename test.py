from SamyAdel_22010107 import Unconstrained_Optimizer


def test_unconstrained_optimizer():
    fn1 = "x_0**3-x_0"
    best_point1, best_value1 = Unconstrained_Optimizer(fn1, n_vars=1, minimize=True)
    assert best_point1 == 0.5774
    assert round(best_value1, 4) == -0.3849
    fn2 = "20 * x_0 + 26 * x_1 +4 * x_0 * x_1 - 4 * x_0**2 - 3 * x_1**2"
    best_point2, best_value2 = Unconstrained_Optimizer(fn2, n_vars=2, minimize=False)
    assert best_point2 == (7.0, 9.0)
    assert round(best_value2, 4) == 187.0


if __name__ == "__main__":
    test_unconstrained_optimizer()
