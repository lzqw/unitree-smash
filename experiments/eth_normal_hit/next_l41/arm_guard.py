"""T06 conservative arm projection, six joints in R7 order. NumPy, no Isaac imports.

All torques here are requests or simulator proxies. A returned setpoint must
still be verified where it is written and after the physics step. No fallback
command is produced on infeasibility.
"""
import numpy as np

JOINTS = tuple("joint%d" % i for i in range(1, 7))
KM = (4.8, 4.8, 4.2, 2.4, 2.4, 1.8)
EFFORT = (30., 32., 25., 12., 12., 8.)
SPEED = (3.14, 3.14, 3.14, 3.92, 3.92, 3.92)
V = 24.
PLAN_A = 8.
HARD_A = 8.5
KP, KD = 80., 4.


class Infeasible(RuntimeError):
    """No admissible six-axis command for at least one row."""
    def __init__(self, reason, mask):
        self.rows = np.flatnonzero(mask).tolist()
        super().__init__(f"{reason} at flat rows {self.rows[:16]}")


def _array(a, shape=None):
    x = np.asarray(a, dtype=np.float64)
    if not x.ndim or x.shape[-1] != 6 or (shape is not None and x.shape != shape):
        raise ValueError("six-axis shape mismatch")
    if not np.isfinite(x).all():
        raise ValueError("non-finite axis input")
    return x


def _bound(a, shape):
    x = _array(a)
    return np.broadcast_to(x, shape)


def _power(t, w):
    return np.sum(np.square(t / KM) + np.maximum(t * w, 0.), axis=-1)


def _check(t, w):
    p = _power(t, w)
    signed = ((t / KM) ** 2 + t * w).sum(-1)
    bad = (~np.isfinite(p) | ~np.isfinite(signed) | (p > PLAN_A * V)
           | (np.abs(signed) > HARD_A * V))
    if bad.any():
        raise Infeasible("planning or signed-current check", bad)
    return p / V


def project(tau_request, qd, *, lower=None, upper=None, budget_a=PLAN_A):
    """Closest point to the box-limited request along a feasible line.

    Each interval's closest point to zero minimizes its convex power. Along
    the segment to the clamped request the sign is fixed and absolute torque
    never decreases, so both coefficients of incremental power are nonnegative.
    """
    t = _array(tau_request)
    budget_a = np.broadcast_to(np.asarray(budget_a, dtype=np.float64), t.shape[:-1])
    if not (np.isfinite(budget_a) & (budget_a > 0.) & (budget_a <= PLAN_A)).all():
        raise ValueError("planning budget must be in (0, 8] A")
    w = _array(qd, t.shape)
    lo = np.broadcast_to(-np.array(EFFORT), t.shape)
    hi = np.broadcast_to(EFFORT, t.shape)
    if (lower is None) != (upper is None):
        raise ValueError("both torque bounds required")
    if lower is not None:
        lo = np.maximum(lo, _bound(lower, t.shape))
        hi = np.minimum(hi, _bound(upper, t.shape))
    empty = (lo > hi).any(-1)
    if empty.any():
        raise Infeasible("empty torque interval", empty)
    anchor = np.clip(np.zeros_like(t), lo, hi)
    request = np.clip(t, lo, hi)
    budget = V * budget_a
    used = _power(anchor, w)
    if (used > budget).any():
        raise Infeasible("minimum box power exceeds budget", used > budget)
    gap = budget - used
    delta = request - anchor
    a = np.square(delta / KM).sum(-1)
    b = (2. * (anchor / KM) * (delta / KM) + np.maximum(delta * w, 0.)).sum(-1)
    den = b + np.sqrt(b * b + 4. * a * gap)
    over = _power(request, w) > budget
    root = np.divide(2. * gap, den, out=np.zeros_like(gap), where=den > 0.)
    alpha = np.where(over, np.clip(root, 0., 1.), 1.)
    def interpolate(x):
        return np.where(over[..., None], np.clip(anchor + x[..., None] * delta, lo, hi), request)
    projected = interpolate(alpha)
    # Retreat on rounding only, never widen the physical comparison.
    for _ in range(8):
        bad = _power(projected, w) > budget
        if not bad.any():
            break
        alpha = np.where(bad, np.nextafter(alpha, 0.), alpha)
        projected = interpolate(alpha)
    if (_power(projected, w) > budget).any():
        raise Infeasible("floating point budget", _power(projected, w) > budget)
    amps = _check(projected, w)
    return dict(tau=projected, alpha=alpha, conservative_a=amps, power_limited=over,
                mechanical_limited=(t != request).any(-1), anchor=anchor,
                velocity_excess=np.abs(w) > SPEED)


def command(q_request, q, qd, q_min, q_max, *, joint_names, previous=None,
            max_delta_rad=None):
    """Predict implicit PD effort with zero feed-forward and velocity target.

    q_min/q_max include actuator position and policy reachability. The optional
    previous-command box is independent of the plant's existing speed caps.
    Supply both history and a bound or neither. Do not reset history on a skill
    switch. No estimate is clipped to the diagnostic thresholds.
    """
    if tuple(joint_names) != JOINTS:
        raise ValueError("unexpected joint order")
    des = _array(q_request)
    q, w = _array(q, des.shape), _array(qd, des.shape)
    low, high = _bound(q_min, des.shape), _bound(q_max, des.shape)
    if (previous is None) != (max_delta_rad is None):
        raise ValueError("history and delta must be paired")
    if previous is not None:
        prev = _array(previous, des.shape)
        span = _bound(max_delta_rad, des.shape)
        if np.any(span < 0.):
            raise ValueError("negative rate bound")
        low, high = np.maximum(low, prev - span), np.minimum(high, prev + span)
    empty = (low > high).any(-1)
    if empty.any():
        raise Infeasible("empty position or rate interval", empty)

    def pd(target):
        return np.clip(KP * (target - q) - KD * w, -np.array(EFFORT), EFFORT)
    bounded = np.clip(des, low, high)
    tau = pd(bounded)
    # Reserve 2.4 mW for position inversion and subsequent float32 serialization
    # only where 8 A would already be exceeded. Verify the actual write separately.
    limit = _power(tau, w) > PLAN_A * V
    allocation = project(tau, w, lower=pd(low), upper=pd(high),
                         budget_a=np.where(limit, PLAN_A - 0.0001, PLAN_A))
    projected = np.where(limit[..., None], allocation["tau"], tau)
    inverse = q + (projected + KD * w) / KP
    sent = np.where(projected != tau, np.clip(inverse, low, high), bounded)
    delivered = pd(sent)
    amps = _check(delivered, w)
    return dict(q_send=sent, tau_requested=pd(des), tau_planned=delivered,
                planned_a=amps, alpha=np.where(limit, allocation["alpha"], 1.),
                power_limited=limit, position_limited=(bounded != des).any(-1),
                velocity_excess=np.abs(w) > SPEED)
