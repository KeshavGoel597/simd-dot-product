#include <vector>
#include <fstream>
#include <string>
#include <filesystem>
#include <studentlib.h>

namespace solution {
namespace {
std::vector<double> read_vec(const std::string &path, int n) {
    std::vector<double> data(n);
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char*>(data.data()), sizeof(double) * n);
    return data;
}

std::string write_scalar(double value) {
    const std::string out_path = (std::filesystem::temp_directory_path() / "dot_out.dat").string();
    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(&value), sizeof(double));
    return out_path;
}
} // namespace

std::string compute(const std::string &a_path, const std::string &b_path, int n) {
    auto a = read_vec(a_path, n);
    auto b = read_vec(b_path, n);

    double acc = 0.0;
    for (int i = 0; i < n; ++i) {
        acc += a[i] * b[i];
    }

    return write_scalar(acc);
}
} // namespace solution
