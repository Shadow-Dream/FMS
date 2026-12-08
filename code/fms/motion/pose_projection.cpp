#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>

namespace {
using Eigen::Matrix3d;
using Eigen::Vector3d;
using Joints = std::array<Vector3d, 22>;
using Rotations = std::array<Matrix3d, 22>;
using Goals = std::array<Vector3d, 6>;
using Residual = Eigen::Matrix<double, 19, 1>;
using Jacobian = Eigen::Matrix<double, 19, 69>;
constexpr std::array<int, 22> parent{
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19
};

bool ancestor(int joint, int pivot) {
    for (int k = parent[joint]; k >= 0; k = parent[k])
        if (k == pivot) return true;
    return false;
}

const auto descendants = [] {
    std::array<std::array<bool, 22>, 22> out{};
    for (int j = 0; j < 22; ++j)
        for (int p = 0; p < j; ++p) out[j][p] = ancestor(j, p);
    return out;
}();

Vector3d load(const float* row, int joint) {
    return Eigen::Map<const Eigen::Vector3f>(row + 3 * joint).cast<double>();
}

Matrix3d read_rotation(const float* row) {
    Matrix3d m;
    m.row(0) = Eigen::Map<const Eigen::Vector3f>(row).cast<double>().normalized();
    Vector3d second = Eigen::Map<const Eigen::Vector3f>(row + 3).cast<double>();
    second -= m.row(0).dot(second) * m.row(0).transpose();
    m.row(1) = second.normalized();
    m.row(2) = m.row(0).cross(m.row(1));
    return m;
}

void save_rotation(float* row, const Matrix3d& rotation) {
    Eigen::Map<Eigen::Vector3f>{row} = rotation.row(0).transpose().cast<float>();
    Eigen::Map<Eigen::Vector3f>{row + 3} = rotation.row(1).transpose().cast<float>();
}

Matrix3d cross_matrix(const Vector3d& p) {
    Matrix3d out;
    out << 0, -p.z(), p.y(), p.z(), 0, -p.x(), -p.y(), p.x(), 0;
    return out;
}

int floor_joint(const Joints& joints) {
    return int(std::min_element(joints.begin(), joints.end(), [](const auto& a, const auto& b) {
        return a.y() < b.y();
    }) - joints.begin());
}

Residual residual(const Joints& pose, const Goals& goals, const int* tracked, int foot) {
    Residual r;
    for (int j = 0; j < 6; ++j) r.segment<3>(3 * j) = goals[j] - pose[tracked[j]];
    r[18] = 3.0 * std::max(0.0, -pose[foot].y());
    return r;
}

Jacobian jacobian(const Joints& pose, const int* tracked, int foot) {
    Jacobian j = Jacobian::Zero();
    for (int i = 0; i < 6; ++i) {
        const int joint = tracked[i];
        j.block<3, 3>(3 * i, 0).setIdentity();
        for (int p = parent[joint]; p >= 0; p = parent[p])
            j.block<3, 3>(3 * i, 3 * (p + 1)) = cross_matrix(pose[p] - pose[joint]);
    }
    if (pose[foot].y() < 0.001) {
        j(18, 1) = 3.0;
        for (int p = parent[foot]; p >= 0; p = parent[p])
            j.block<1, 3>(18, 3 * (p + 1)) = 3.0 * cross_matrix(pose[p] - pose[foot]).row(1);
    }
    return j;
}

template <class Delta>
void update(Joints& pose, Rotations& rotations, const Delta& delta, double fraction) {
    const Vector3d shift = fraction * delta.template head<3>();
    for (Vector3d& point : pose) point += shift;
    for (int p = 0; p < 22; ++p) {
        Vector3d angle = fraction * delta.template segment<3>(3 * (p + 1));
        const double size = angle.norm();
        if (size < 1e-12) continue;
        const Matrix3d turn = Eigen::AngleAxisd(size, angle / size).toRotationMatrix();
        rotations[p] = turn * rotations[p];
        for (int j = p + 1; j < 22; ++j) {
            if (!descendants[j][p]) continue;
            pose[j] = pose[p] + turn * (pose[j] - pose[p]);
            rotations[j] = turn * rotations[j];
        }
    }
}

void solve(float* row, const Goals& goals, const int* tracked, int iterations, double tolerance) {
    Joints pose;
    Rotations rotations;
    for (int j = 0; j < 22; ++j) {
        pose[j] = load(row, j);
        const Matrix3d rel = read_rotation(row + 132 + 6*j);
        rotations[j] = j ? Matrix3d(rotations[parent[j]] * rel) : rel;
    }
    double damping = .001;
    bool changed = false;
    for (int step = 0; step < iterations; ++step) {
        const int foot = floor_joint(pose);
        const Residual r = residual(pose, goals, tracked, foot);
        const double initial = r.squaredNorm();
        if (initial <= 6.0 * tolerance * tolerance) break;
        // Solve the damped system in residual coordinates.
        const Jacobian j = jacobian(pose, tracked, foot);
        Eigen::Matrix<double, 19, 19> normal = j * j.transpose();
        normal.diagonal().array() += damping;
        const Eigen::Matrix<double, 69, 1> delta = j.transpose() * normal.llt().solve(r);
        double fraction = 1.0;
        for (int p = 0; p < 22; ++p)
            fraction = std::min(fraction, .32 / std::max(1e-12, delta.segment<3>(3*(p+1)).norm()));
        fraction = std::min(fraction, .12 / std::max(1e-12, delta.head<3>().norm()));
        bool accepted = false;
        for (int trial = 0; trial < 3; ++trial) {
            Joints moved = pose;
            Rotations turned = rotations;
            update(moved, turned, delta, fraction);
            const double after = residual(moved, goals, tracked, floor_joint(moved)).squaredNorm();
            if (after < initial) {
                pose = moved;
                rotations = turned;
                changed = accepted = true;
                break;
            }
            fraction *= .5;
        }
        damping = accepted ? std::max(.00005, damping * .5) : damping * 8.0;
    }
    if (!changed) return;
    const double lift = std::max(0.0, -pose[floor_joint(pose)].y());
    for (int j = 0; j < 22; ++j) {
        pose[j].y() += lift;
        Eigen::Map<Eigen::Vector3f>{row + 3*j} = pose[j].cast<float>();
        const Matrix3d rel = j ? Matrix3d(rotations[parent[j]].transpose() * rotations[j]) : rotations[j];
        save_rotation(row + 132 + 6*j, rel);
    }
}
}

extern "C" void fit_pose(float* pose, const double* targets, const int* tracked,
                         int iterations, double tolerance) {
    Goals goals;
    for (int j = 0; j < 6; ++j)
        goals[j] = Eigen::Map<const Vector3d>(targets + 3 * j);
    solve(pose, goals, tracked, iterations, tolerance);
}
