#include <vector>
#include <stdexcept>
#include <cmath>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

// Решение Ax = b методом Гаусса-Жордана.
// A_flat — "плоский" вектор длины n*n, b — длины n.
std::vector<double> gauss_jordan_solve(const std::vector<double>& A_flat,
                                       const std::vector<double>& b,
                                       int n,
                                       double eps = 1e-12) {
    if (n <= 0) {
        throw std::invalid_argument("n must be positive");
    }
    if (static_cast<int>(A_flat.size()) != n * n) {
        throw std::invalid_argument("A size must be n*n");
    }
    if (static_cast<int>(b.size()) != n) {
        throw std::invalid_argument("b size must be n");
    }

    // Строим расширенную матрицу [A | b]
    std::vector<double> aug(n * (n + 1));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            aug[i * (n + 1) + j] = A_flat[i * n + j];
        }
        aug[i * (n + 1) + n] = b[i];
    }

    // Гаусс-Жордан с частичным выбором главного элемента
    for (int col = 0; col < n; ++col) {
        // поиск опорного элемента
        int pivot_row = col;
        double max_val = std::fabs(aug[col * (n + 1) + col]);
        for (int row = col + 1; row < n; ++row) {
            double val = std::fabs(aug[row * (n + 1) + col]);
            if (val > max_val) {
                max_val = val;
                pivot_row = row;
            }
        }

        if (max_val < eps) {
            throw std::runtime_error("Matrix is singular or ill-conditioned");
        }

        // перестановка строк
        if (pivot_row != col) {
            for (int j = 0; j < n + 1; ++j) {
                std::swap(aug[col * (n + 1) + j],
                          aug[pivot_row * (n + 1) + j]);
            }
        }

        // нормировка ведущей строки
        double pivot = aug[col * (n + 1) + col];
        for (int j = 0; j < n + 1; ++j) {
            aug[col * (n + 1) + j] /= pivot;
        }

        // зануление в остальных строках
        for (int row = 0; row < n; ++row) {
            if (row == col) continue;
            double factor = aug[row * (n + 1) + col];
            if (std::fabs(factor) < eps) continue;
            for (int j = 0; j < n + 1; ++j) {
                aug[row * (n + 1) + j] -= factor * aug[col * (n + 1) + j];
            }
        }
    }

    std::vector<double> x(n);
    for (int i = 0; i < n; ++i) {
        x[i] = aug[i * (n + 1) + n];
    }
    return x;
}

// Биндинг
PYBIND11_MODULE(_gauss, m) {
    m.doc() = "Gaussian-Jordan solver bindings";
    m.def("gauss_jordan_solve", &gauss_jordan_solve,
          py::arg("A_flat"), py::arg("b"), py::arg("n"), py::arg("eps") = 1e-12,
          "Solve linear system Ax=b using Gauss-Jordan elimination.\n\n"
          "Arguments:\n"
          "  A_flat: list of length n*n (row-major)\n"
          "  b: list of length n\n"
          "  n: matrix size\n"
          "  eps: pivot tolerance\n");
}