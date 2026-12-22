"""Panda control in MuJoCo: inverse kinematics, smooth joint moves, gripper."""
import numpy as np
import mujoco

TCP_OFFSET = 0.1034  # hand origin -> centre of the fingertip pads (m)
ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]
HOME_Q = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
GRIP_OPEN, GRIP_CLOSED = 255.0, 0.0


def quat_to_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def rot_err(R_target, R):
    """Axis-angle error that rotates R onto R_target (world frame)."""
    Re = R_target @ R.T
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, Re.reshape(-1))
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


class Panda:
    def __init__(self, model, data, on_step=None, grip_kp=1500.0):
        self.m, self.d = model, data
        # Menagerie's gripper servo is soft (kp = 100 N/m -> ~3 N on a 50 mm part). Stiffen it
        # so the squeeze is ~40-70 N, close to the real Franka Hand (70 N continuous).
        a = model.actuator("actuator8").id
        model.actuator_gainprm[a, 0] = grip_kp * 0.04 / 255
        model.actuator_biasprm[a, 1:3] = [-grip_kp, -0.1 * grip_kp]
        self.on_step = on_step  # callback(model, data) e.g. viewer sync or video
        self.qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in ARM_JOINTS])
        self.dadr = np.array([model.jnt_dofadr[model.joint(j).id] for j in ARM_JOINTS])
        self.lo = model.jnt_range[[model.joint(j).id for j in ARM_JOINTS], 0]
        self.hi = model.jnt_range[[model.joint(j).id for j in ARM_JOINTS], 1]
        self.hand = model.body("hand").id
        self.fingers = [model.body("left_finger").id, model.body("right_finger").id]
        self.finger_q = [model.jnt_qposadr[model.joint(j).id] for j in ("finger_joint1", "finger_joint2")]
        self.scratch = mujoco.MjData(model)
        self.grip = GRIP_OPEN
        # Gripper "down" orientation is taken from the home pose.
        self.set_q(HOME_Q)
        self.R_down = self.tcp_pose(self.d)[1]

    # ---------- kinematics ----------
    def tcp_pose(self, d):
        R = d.xmat[self.hand].reshape(3, 3).copy()
        p = d.xpos[self.hand] + R[:, 2] * TCP_OFFSET
        return p, R

    def down_rotation(self, yaw):
        """Gripper pointing down; finger closing axis rotated by yaw about world z."""
        c, s = np.cos(yaw), np.sin(yaw)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        return Rz @ self.R_down

    def finger_axis(self, R):
        return R[:, 1]  # fingers slide along the hand's y axis

    def ik(self, p_target, R_target, q0=None, iters=300, tol=1e-4):
        d = self.scratch
        d.qpos[:] = self.d.qpos
        q = (self.d.qpos[self.qadr] if q0 is None else q0).copy()
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        err = np.inf
        for _ in range(iters):
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            p, R = self.tcp_pose(d)
            e = np.concatenate([p_target - p, 0.5 * rot_err(R_target, R)])
            err = np.linalg.norm(e[:3]) + 0.1 * np.linalg.norm(e[3:])
            if err < tol:
                break
            mujoco.mj_jac(self.m, d, jacp, jacr, p, self.hand)
            J = np.vstack([jacp[:, self.dadr], jacr[:, self.dadr]])
            lam = 1e-2
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            # light pull towards home keeps the elbow in a sensible configuration
            dq += 0.02 * (np.eye(7) - np.linalg.pinv(J) @ J) @ (HOME_Q - q)
            q = np.clip(q + dq, self.lo + 1e-3, self.hi - 1e-3)
        return q, err

    # ---------- motion ----------
    def set_q(self, q):
        self.d.qpos[self.qadr] = q
        self.d.qvel[self.dadr] = 0
        self.d.ctrl[:7] = q
        self.d.ctrl[7] = self.grip
        mujoco.mj_forward(self.m, self.d)

    def step(self, n=1):
        for _ in range(n):
            # gravity compensation on the arm, as the real Panda controller does
            self.d.qfrc_applied[self.dadr] = self.d.qfrc_bias[self.dadr]
            mujoco.mj_step(self.m, self.d)
            if self.on_step:
                self.on_step(self.m, self.d)

    def move_q(self, q_goal, duration=1.5, settle=0.2):
        q_start = self.d.ctrl[:7].copy()
        n = max(1, int(duration / self.m.opt.timestep))
        for i in range(1, n + 1):
            s = i / n
            s = 3 * s**2 - 2 * s**3  # smooth start and stop
            self.d.ctrl[:7] = q_start + s * (q_goal - q_start)
            self.d.ctrl[7] = self.grip
            self.step()
        self.step(int(settle / self.m.opt.timestep))

    def move_to(self, p, R, duration=1.5):
        q, err = self.ik(p, R, q0=self.d.ctrl[:7].copy())
        if err > 5e-3:
            return False
        self.move_q(q, duration)
        return True

    def gripper(self, open_, duration=0.6, width=0.08):
        """Open to `width` metres (max 0.08) or close fully."""
        self.grip = float(np.clip(width / 0.08, 0, 1) * GRIP_OPEN) if open_ else GRIP_CLOSED
        self.d.ctrl[7] = self.grip
        self.step(int(duration / self.m.opt.timestep))

    def finger_gap(self):
        return float(self.d.qpos[self.finger_q[0]] + self.d.qpos[self.finger_q[1]])
