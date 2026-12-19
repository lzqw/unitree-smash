// Ultra-fast zero-allocation C++ RK4 batch kernel for Embodied AlphaZero MCTS (`next_l41`).
// Exports C ABI functions (releasing Python GIL automatically via ctypes):
//   1. `rollout_flight_batch_c`: batched shuttle flight RK4 with net crossing & landing interpolation.
//   2. `opp_trajs_batch_c`: batched 2-step drag-aware shooting + 38-step forward RK4 trajectories & 17D summaries.

#include <cmath>
#include <algorithm>

static inline void rk4_step_scalar(
    double& px, double& py, double& pz,
    double& vx, double& vy, double& vz,
    double dt, double dk
) {
    const double hdt = 0.5 * dt;
    const double dt6 = dt / 6.0;

    const double s1 = std::sqrt(vx * vx + vy * vy + vz * vz);
    const double k1 = -dk * s1;
    const double a1x = k1 * vx, a1y = k1 * vy, a1z = -9.81 + k1 * vz;

    const double v2x = vx + hdt * a1x, v2y = vy + hdt * a1y, v2z = vz + hdt * a1z;
    const double s2 = std::sqrt(v2x * v2x + v2y * v2y + v2z * v2z);
    const double k2 = -dk * s2;
    const double a2x = k2 * v2x, a2y = k2 * v2y, a2z = -9.81 + k2 * v2z;

    const double v3x = vx + hdt * a2x, v3y = vy + hdt * a2y, v3z = vz + hdt * a2z;
    const double s3 = std::sqrt(v3x * v3x + v3y * v3y + v3z * v3z);
    const double k3 = -dk * s3;
    const double a3x = k3 * v3x, a3y = k3 * v3y, a3z = -9.81 + k3 * v3z;

    const double v4x = vx + dt * a3x, v4y = vy + dt * a3y, v4z = vz + dt * a3z;
    const double s4 = std::sqrt(v4x * v4x + v4y * v4y + v4z * v4z);
    const double k4 = -dk * s4;
    const double a4x = k4 * v4x, a4y = k4 * v4y, a4z = -9.81 + k4 * v4z;

    px += dt6 * (vx + 2.0 * v2x + 2.0 * v3x + v4x);
    py += dt6 * (vy + 2.0 * v2y + 2.0 * v3y + v4y);
    pz += dt6 * (vz + 2.0 * v2z + 2.0 * v3z + v4z);
    vx += dt6 * (a1x + 2.0 * a2x + 2.0 * a3x + a4x);
    vy += dt6 * (a1y + 2.0 * a2y + 2.0 * a3y + a4y);
    vz += dt6 * (a1z + 2.0 * a2z + 2.0 * a3z + a4z);
}

extern "C" {

void rollout_flight_batch_c(
    int n,
    const double* p0,      // (n, 3)
    const double* v0,      // (n, 3)
    double dk,
    double net_x_m,
    double dt,
    int n_steps,
    double* out_lx,        // (n,)
    double* out_ly,        // (n,)
    double* out_nz         // (n,)
) {
    for (int i = 0; i < n; ++i) {
        double px = p0[3 * i + 0], py = p0[3 * i + 1], pz = p0[3 * i + 2];
        double vx = v0[3 * i + 0], vy = v0[3 * i + 1], vz = v0[3 * i + 2];
        bool crossed = false;
        bool landed = false;
        double lx = px, ly = py, nz = -10.0;

        for (int s = 0; s < n_steps; ++s) {
            const double opx = px, opy = py, opz = pz;
            rk4_step_scalar(px, py, pz, vx, vy, vz, dt, dk);

            if (!crossed && opx <= net_x_m && px > net_x_m) {
                const double den = std::max(px - opx, 1e-6);
                const double frac = std::clamp((net_x_m - opx) / den, 0.0, 1.0);
                nz = opz + frac * (pz - opz);
                crossed = true;
            }
            if (pz <= 0.0) {
                const double den = std::max(opz - pz, 1e-6);
                const double frac = std::clamp(opz / den, 0.0, 1.0);
                lx = opx + frac * (px - opx);
                ly = opy + frac * (py - opy);
                landed = true;
                break;
            }
        }
        if (!landed) {
            lx = px;
            ly = py;
        }
        out_lx[i] = lx;
        out_ly[i] = ly;
        out_nz[i] = nz;
    }
}

void opp_trajs_batch_c(
    int b_tot,
    const double* p0,       // (b_tot, 3)
    const double* tgt,      // (b_tot, 3)
    const double* tf,       // (b_tot,)
    double dk,
    int n_steps,            // 38
    double dt_f,            // 0.04
    int store_full,         // 0 or 1
    float* out_summaries,   // (b_tot, 17)
    float* out_pos_hist,    // (b_tot, n_steps, 3) if store_full else nullptr
    float* out_vel_hist     // (b_tot, n_steps, 3) if store_full else nullptr
) {
    const int i_early = n_steps / 4;
    const int i_mid = n_steps / 2;
    const float t_mid = static_cast<float>((i_mid + 1) * dt_f);
    const double scale = (dk > 0.10) ? 1.45 : 0.95;

    for (int i = 0; i < b_tot; ++i) {
        const double p0x = p0[3 * i + 0], p0y = p0[3 * i + 1], p0z = p0[3 * i + 2];
        const double tx = tgt[3 * i + 0], ty = tgt[3 * i + 1], tz = tgt[3 * i + 2];
        const double tfi = tf[i];
        const double dpx = tx - p0x, dpy = ty - p0y, dpz = tz - p0z;

        double v0x, v0y, v0z;
        if (dk > 0.10) {
            const double l_aero = 1.0 / dk;
            const double sx = (dpx > 0.0) ? 1.0 : ((dpx < 0.0) ? -1.0 : 0.0);
            const double sy = (dpy > 0.0) ? 1.0 : ((dpy < 0.0) ? -1.0 : 0.0);
            v0x = sx * (l_aero / tfi) * (std::exp(std::min(2.3, std::abs(dpx) / l_aero)) - 1.0);
            v0y = sy * (l_aero / tfi) * (std::exp(std::min(1.6, std::abs(dpy) / l_aero)) - 1.0);
            v0z = ((dpz + 0.5 * 9.81 * tfi * tfi) / tfi) * 1.32;
        } else {
            v0x = dpx / tfi;
            v0y = dpy / tfi;
            v0z = (dpz + 0.5 * 9.81 * tfi * tfi) / tfi;
        }

        const double dt_shoot = tfi / 12.0;
        for (int iter = 0; iter < 2; ++iter) {
            double px = p0x, py = p0y, pz = p0z;
            double vx = v0x, vy = v0y, vz = v0z;
            for (int st = 0; st < 12; ++st) {
                rk4_step_scalar(px, py, pz, vx, vy, vz, dt_shoot, dk);
            }
            v0x += scale * (tx - px) / tfi;
            v0y += scale * (ty - py) / tfi;
            v0z += scale * (tz - pz) / tfi;
        }
        if (dk > 0.10 && v0z < 5.5) {
            v0z = std::max(v0z, 7.2);
        }

        double px = p0x, py = p0y, pz = p0z;
        double vx = v0x, vy = v0y, vz = v0z;
        float* sum_row = out_summaries + 17 * i;
        float* ph_base = store_full ? (out_pos_hist + (i * n_steps * 3)) : nullptr;
        float* vh_base = store_full ? (out_vel_hist + (i * n_steps * 3)) : nullptr;

        for (int st = 0; st < n_steps; ++st) {
            if (pz > 0.02) {
                rk4_step_scalar(px, py, pz, vx, vy, vz, dt_f, dk);
            } else {
                vx = 0.0;
                vy = 0.0;
                vz = 0.0;
            }
            if (store_full) {
                ph_base[3 * st + 0] = static_cast<float>(px);
                ph_base[3 * st + 1] = static_cast<float>(py);
                ph_base[3 * st + 2] = static_cast<float>(pz);
                vh_base[3 * st + 0] = static_cast<float>(vx);
                vh_base[3 * st + 1] = static_cast<float>(vy);
                vh_base[3 * st + 2] = static_cast<float>(vz);
            }
            if (st == i_early) {
                sum_row[0] = static_cast<float>(px);
                sum_row[1] = static_cast<float>(py);
                sum_row[2] = static_cast<float>(pz);
                sum_row[3] = static_cast<float>(vx);
                sum_row[4] = static_cast<float>(vy);
                sum_row[5] = static_cast<float>(vz);
            } else if (st == i_mid) {
                sum_row[6] = static_cast<float>(px);
                sum_row[7] = static_cast<float>(py);
                sum_row[8] = static_cast<float>(pz);
                sum_row[9] = static_cast<float>(vx);
                sum_row[10] = static_cast<float>(vy);
                sum_row[11] = static_cast<float>(vz);
            }
        }
        sum_row[12] = static_cast<float>(px);
        sum_row[13] = static_cast<float>(py);
        sum_row[14] = static_cast<float>(pz);
        sum_row[15] = t_mid;
        sum_row[16] = 0.00308f;
    }
}

}  // extern "C"
