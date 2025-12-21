import numpy as np
from mlops_hw1_gauss import gauss_jordan_solve


def test_small_system():
    A = np.array([[3.0, 2.0],
                  [1.0, 2.0]])
    b = np.array([5.0, 5.0])
    x_ref = np.linalg.solve(A, b)

    A_flat = A.flatten().tolist()
    b_list = b.tolist()

    x = np.array(gauss_jordan_solve(A_flat, b_list, A.shape[0]))

    assert np.allclose(x, x_ref, atol=1e-9)
    print("test_small_system passed")


def test_random_system(n=5, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n))
    A = A.T @ A + np.eye(n) * 1e-3  # делаем A невырожденной
    b = rng.normal(size=n)

    x_ref = np.linalg.solve(A, b)

    A_flat = A.flatten().tolist()
    b_list = b.tolist()

    x = np.array(gauss_jordan_solve(A_flat, b_list, n))

    assert np.allclose(x, x_ref, atol=1e-8)
    print("test_random_system passed")


if __name__ == "__main__":
    test_small_system()
    test_random_system()
    print("All tests passed")