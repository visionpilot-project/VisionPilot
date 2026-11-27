"""
Nonlinear MPC for lane keeping and speed tracking.

Kinematic bicycle model with a first-order steering
State = [x, y, v, theta, delta], inputs = [a, delta_cmd].
  x' = v cos(theta), y' = v sin(theta), v' = a, theta' = v tan(delta) / L, delta' = (delta_cmd - delta) / tau
Ego-centric frame: x forward, y left, theta measured from the x axis.
Lane reference: lane center as a cubic in the ego frame, y_ref(x) = c0 + c1 x + c2 x^2 + c3 x^3.

The NLP (CasADi + IPOPT) is built once in __init__; per tick only the parameters
(initial state, previous input, lane coefficients, target speed) are updated.
"""
import math
import os
import time

import casadi as ca
import numpy as np
import yaml


def lane_coeffs_plausible(coeffs, last_accepted, gate):
    """
    Reject lane fits that are physically implausible before they reach the MPC.
    Returns (accepted, reason). last_accepted is the last accepted [c0, c1 ...] or None.
    """
    c0, c1 = float(coeffs[0]), float(coeffs[1])
    if abs(c0) > gate['max_offset_m']:
        return False, f"offset {c0:+.2f} m out of range"
    if abs(c1) > gate['max_heading_rad']:
        return False, f"heading {c1:+.3f} rad out of range"
    if last_accepted is not None:
        d0 = c0 - float(last_accepted[0])
        d1 = c1 - float(last_accepted[1])
        if abs(d0) > gate['max_offset_jump_m']:
            return False, f"offset jump {d0:+.2f} m"
        if abs(d1) > gate['max_heading_jump_rad']:
            return False, f"heading jump {d1:+.3f} rad"
    return True, ''


def bicycle_rhs(x, u, wheelbase, tau):
    """Kinematic bicycle with first-order steering lag. x = [x, y, v, theta, delta], u = [a, delta_cmd]."""
    v = x[2]
    theta = x[3]
    delta = x[4]
    a = u[0]
    delta_cmd = u[1]
    return ca.vertcat(
        v * ca.cos(theta),
        v * ca.sin(theta),
        a,
        v * ca.tan(delta) / wheelbase,
        (delta_cmd - delta) / tau,
    )


def rk4_step(x, u, dt, wheelbase, tau):
    """One rk4 integration step of the model."""
    k1 = bicycle_rhs(x, u, wheelbase, tau)
    k2 = bicycle_rhs(x + dt / 2 * k1, u, wheelbase, tau)
    k3 = bicycle_rhs(x + dt / 2 * k2, u, wheelbase, tau)
    k4 = bicycle_rhs(x + dt * k3, u, wheelbase, tau)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


class MPCController:

    def __init__(self, cfg, dt):
        self.cfg = cfg
        self.N = int(cfg['horizon_steps'])
        self.dt = float(dt)
        self.L = float(cfg['wheelbase_m'])
        self.tau = max(float(cfg['steering_lag_s']), 1e-3)
        self.max_steer = float(cfg['max_steer_rad'])
        self.max_steer_rate = float(cfg['max_steer_rate_rad_s'])
        self.a_min = float(cfg['accel_min'])
        self.a_max = float(cfg['accel_max'])
        self.max_lat_accel = float(cfg['max_lat_accel'])

        self._build()
        self.reset()

    def _build(self):
        N, dt, L, tau = self.N, self.dt, self.L, self.tau
        opti = ca.Opti()

        X = opti.variable(5, N + 1)
        U = opti.variable(2, N)

        # Parameters, changed every tick without rebuilding the problem
        x0 = opti.parameter(5)
        u_prev = opti.parameter(2)   # [a, delta_cmd] applied on the previous tick
        v_ref = opti.parameter()
        coeffs = opti.parameter(4)   # lane center y(x) = c0 + c1 x + c2 x^2 + c3 x^3

        Q = ca.diag(ca.DM(self.cfg['Q']))
        R = ca.diag(ca.DM(self.cfg['R']))
        Rd = ca.diag(ca.DM(self.cfg['Rd']))
        Qf = float(self.cfg['terminal_scale']) * Q

        def stage_error(xk):
            y_ref = coeffs[0] + coeffs[1] * xk[0] + coeffs[2] * xk[0] ** 2 + coeffs[3] * xk[0] ** 3
            dy_ref = coeffs[1] + 2 * coeffs[2] * xk[0] + 3 * coeffs[3] * xk[0] ** 2
            theta_ref = ca.atan(dy_ref)
            return ca.vertcat(xk[1] - y_ref, xk[3] - theta_ref, xk[2] - v_ref)

        cost = 0
        for k in range(N):
            e = stage_error(X[:, k])
            cost += ca.mtimes([e.T, Q, e]) + ca.mtimes([U[:, k].T, R, U[:, k]])
            du = U[:, k] - (u_prev if k == 0 else U[:, k - 1])
            cost += ca.mtimes([du.T, Rd, du])
        e_N = stage_error(X[:, N])
        cost += ca.mtimes([e_N.T, Qf, e_N])
        opti.minimize(cost)

        opti.subject_to(X[:, 0] == x0)
        max_step = self.max_steer_rate * dt
        for k in range(N):
            opti.subject_to(X[:, k + 1] == rk4_step(X[:, k], U[:, k], dt, L, tau))
            opti.subject_to(opti.bounded(self.a_min, U[0, k], self.a_max))
            opti.subject_to(opti.bounded(-self.max_steer, U[1, k], self.max_steer))
            opti.subject_to(opti.bounded(-self.max_steer, X[4, k], self.max_steer))

            prev_cmd = u_prev[1] if k == 0 else U[1, k - 1]
            opti.subject_to(opti.bounded(-max_step, U[1, k] - prev_cmd, max_step))

            opti.subject_to(X[2, k + 1] >= 0)
            a_lat = X[2, k] ** 2 * ca.tan(X[4, k]) / L
            opti.subject_to(opti.bounded(-self.max_lat_accel, a_lat, self.max_lat_accel))

        opti.solver(
            'ipopt',
            {'print_time': False},
            {'print_level': 0, 'max_iter': int(self.cfg['max_iter']), 'sb': 'yes'},
        )

        self.opti = opti
        self.X = X
        self.U = U
        self.x0 = x0
        self.u_prev = u_prev
        self.v_ref = v_ref
        self.coeffs = coeffs

    def reset(self):
        """Forget the warm start and the steering estimate (call on lane loss or re-engage)."""
        self._X_guess = None
        self._U_guess = None
        self._delta_est = 0.0

    def _initial_guess(self, x0):
        if self._X_guess is None:
            X = np.tile(x0.reshape(-1, 1), (1, self.N + 1))
            U = np.zeros((2, self.N))
        else:
            # Shift the previous solution one step forward and repeat the last entry
            X = np.hstack([self._X_guess[:, 1:], self._X_guess[:, -1:]])
            U = np.hstack([self._U_guess[:, 1:], self._U_guess[:, -1:]])
        return X, U

    def update(self, lane_coeffs, v, v_ref, u_prev=(0.0, 0.0)):
        """
        Args:
            lane_coeffs: [c0, c1, c2, c3] of the lane center y(x) in the ego frame, meters
            v: current speed, m/s
            v_ref: target speed, m/s
            u_prev: (a, delta_cmd) applied on the previous tick
        Returns:
            dict with:
                a: accel command, m/s^2
                delta: steering command, rad (what to send, after the sign and normalization)
                delta_state: predicted actual wheel angle after this tick, rad
                X: predicted states, 5 x (N+1)
                U: predicted inputs, 2 x N
                success: False if the solver failed (then a = 0 and delta holds the previous command)
                solve_time: seconds
        """
        x0 = np.array([0.0, 0.0, float(v), 0.0, float(self._delta_est)])
        self.opti.set_value(self.x0, x0)
        self.opti.set_value(self.u_prev, [float(u_prev[0]), float(u_prev[1])])
        self.opti.set_value(self.v_ref, float(v_ref))
        self.opti.set_value(self.coeffs, [float(c) for c in lane_coeffs])

        X_guess, U_guess = self._initial_guess(x0)
        self.opti.set_initial(self.X, X_guess)
        self.opti.set_initial(self.U, U_guess)

        t0 = time.perf_counter()
        try:
            sol = self.opti.solve()
            X_opt = np.asarray(sol.value(self.X))
            U_opt = np.asarray(sol.value(self.U))
            success = True
        except RuntimeError as e:
            print(f"[MPC] solver failed: {e}")
            success = False
        solve_time = time.perf_counter() - t0

        if success:
            self._X_guess = X_opt
            self._U_guess = U_opt
            a, delta = float(U_opt[0, 0]), float(U_opt[1, 0])
            self._delta_est = float(X_opt[4, 1])
        else:
            self._X_guess = None
            self._U_guess = None
            X_opt = X_guess
            U_opt = U_guess
            a, delta = 0.0, float(u_prev[1])
            # Propagate the steering estimate toward the held command with the same lag
            alpha = 1.0 - math.exp(-self.dt / self.tau)
            self._delta_est += alpha * (delta - self._delta_est)

        return {
            'a': a,
            'delta': delta,
            'delta_state': self._delta_est,
            'X': X_opt,
            'U': U_opt,
            'success': success,
            'solve_time': solve_time,
        }


def _demo():
    """Solve one sample problem and plot the predicted trajectory against the lane center"""
    import matplotlib.pyplot as plt

    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config', 'control.yaml')
    with open(config_path) as f:
        control_cfg = yaml.safe_load(f)['control']

    dt = 10.0 / 60.0
    mpc = MPCController(control_cfg['mpc'], dt)

    v_ref = control_cfg['target_speed_kph'] / 3.6
    v0 = 0.9 * v_ref  # start slow so the speed tracking is visible
    lane_coeffs = [0.5, 0.0, 0.002, 0.0]

    res = mpc.update(lane_coeffs, v0, v_ref, u_prev=(0.0, 0.0))
    X, U = res['X'], res['U']
    N = mpc.N
    t = np.arange(N + 1) * dt

    print(f"[DEMO] success={res['success']}, solve_time={res['solve_time'] * 1000:.1f} ms")
    print(f"[DEMO] first command: a={res['a']:.3f} m/s^2, delta={np.degrees(res['delta']):.2f} deg")

    lane_y = lambda x: np.polyval(list(reversed(lane_coeffs)), x)
    x_end = max(float(X[0, -1]), 5.0) + 5.0
    x_grid = np.linspace(0.0, x_end, 200)

    fig, ax = plt.subplots(2, 2, figsize=(12, 9))

    # Path in the ego frame
    ax[0, 0].plot(x_grid, lane_y(x_grid), 'k--', label='lane center (reference)')
    ax[0, 0].plot(X[0], X[1], 'o-', color='tab:blue', label='MPC prediction')
    ax[0, 0].plot(0, 0, '*', color='tab:red', markersize=14, label='start (ego frame)')
    ax[0, 0].set_xlabel('x forward [m]')
    ax[0, 0].set_ylabel('y left [m]')
    ax[0, 0].set_title('Path in ego frame')
    ax[0, 0].set_aspect('equal', adjustable='datalim')
    ax[0, 0].legend()
    ax[0, 0].grid(True)

    # Lateral offset over the horizon
    ax[0, 1].plot(t, X[1], 'o-', color='tab:blue', label='predicted y')
    ax[0, 1].plot(t, lane_y(X[0]), 'k--', label='reference y at predicted x')
    ax[0, 1].set_xlabel('time [s]')
    ax[0, 1].set_ylabel('lateral offset [m]')
    ax[0, 1].set_title('Lateral tracking')
    ax[0, 1].legend()
    ax[0, 1].grid(True)

    # Speed over the horizon
    ax[1, 0].plot(t, X[2], 'o-', color='tab:green', label='predicted v')
    ax[1, 0].axhline(v_ref, color='k', linestyle='--', label='v_ref')
    ax[1, 0].set_xlabel('time [s]')
    ax[1, 0].set_ylabel('speed [m/s]')
    ax[1, 0].set_title('Speed tracking')
    ax[1, 0].legend()
    ax[1, 0].grid(True)

    # Inputs and the actual wheel angle over the horizon
    t_u = t[:-1]
    ax[1, 1].step(t_u, U[0], where='post', color='tab:orange', label='accel [m/s^2]')
    ax[1, 1].set_xlabel('time [s]')
    ax[1, 1].set_ylabel('accel [m/s^2]', color='tab:orange')
    ax[1, 1].set_title('Inputs (steering command and actual wheel angle)')
    ax[1, 1].grid(True)
    ax_steer = ax[1, 1].twinx()
    ax_steer.step(t_u, np.degrees(U[1]), where='post', color='tab:purple', label='steer command [deg]')
    ax_steer.plot(t, np.degrees(X[4]), 'o--', color='tab:gray', label='wheel angle [deg]')
    ax_steer.set_ylabel('steering [deg]', color='tab:purple')
    ax_steer.legend(loc='upper right')

    fig.suptitle(f"MPC sample solve: N={N}, dt={dt:.3f}s, tau={mpc.tau:.2f}s, v0={v0:.1f} m/s, v_ref={v_ref:.1f} m/s")
    fig.tight_layout()
    plt.show()


if __name__ == '__main__':
    _demo()
