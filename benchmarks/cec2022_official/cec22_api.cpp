/* Thin C ABI wrapper around untouched official CEC2022/C-Code/cec22_test_func.cpp */

#include <cmath>
using std::abs;

#ifdef _WIN32
  #define EXPORT __declspec(dllexport)
#else
  #define EXPORT
#endif

/* Global buffers declared extern in cec22_test_func.cpp */
double *OShift = nullptr;
double *M = nullptr;
double *y = nullptr;
double *z = nullptr;
double *x_bound = nullptr;
int ini_flag = 0;
int n_flag = 0;
int func_flag = 0;
int *SS = nullptr;

#include "CEC2022/C-Code/cec22_test_func.cpp"

extern "C" {
  EXPORT void cec22_eval(double *x, double *f, int nx, int mx, int func_num) {
    cec22_test_func(x, f, nx, mx, func_num);
  }
}
