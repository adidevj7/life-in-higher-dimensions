"""The extra scoring episode: the organism's fitness and its measures.

Methods (Inner loop: learning); Supplementary S5. After learning, the best weights of every
body are loaded and the whole batch runs one more 10-s episode, forward only, on the same
kernels as learning. Its distance (minus the rolling penalty in the rolling-penalised runs)
is the organism's fitness; the best learning episode is not used as fitness, because a
single lucky episode during learning would otherwise be kept. Measures of the gait are read
from the stored history of this episode.

Keys of each body's record: ``distance``, ``fitness`` (distance minus rolling penalty),
and, when the rolling penalty is on, ``turns`` (net turns in the plane of travel and
gravity), ``turns_per_plane``, ``abs_turns_per_plane``, ``rolling_penalty``,
``rolling_penalty_mode``; plus the measures of ``_episode_measures``.
"""
import gc
import logging
import time

import numpy as np

from lihd.simulator.body_mesh import body_arrays

log = logging.getLogger(__name__)


class ExtraScoring:
    """Mixin of ``Simulator``: the extra scoring episode."""

    def _extra_scoring_episode(self, best_arrays):
        """Load the best weights, run one forward episode for the whole batch, and return
        ``{body index: record}``. The wall time is left in ``self.last_scoring_seconds``."""
        t0 = time.time()
        self._load_brain_arrays(best_arrays)
        self.loss[None] = 0.0
        if self.command_change_penalty > 0:
            self.command_change_acc.fill(0)
        if self.jerk_penalty > 0:
            self.jerk_motion_acc.fill(0)
        self._zero_turn_accumulators()
        self.rollout()

        distance = self.read_distances()
        theta, theta_pl, theta_apl = self._read_turns_all(
            max(self.n_nodes) if self.rolling_on else None)
        penalty = self._rolling_penalty_values(theta)
        fitness = self._selection_fitness(distance, theta)
        rolling = None
        if self.rolling_on:
            rolling = {"theta": theta, "theta_planes": theta_pl, "theta_abs_planes": theta_apl,
                       "penalty": penalty}
        out = self._reduce_measures(list(range(self.B)), distance, fitness, rolling,
                                    want_stage2=True)
        self.last_scoring_seconds = time.time() - t0
        return out

    def _reduce_measures(self, body_ids, distance, fitness, rolling, want_stage2):
        """Copy the episode history to the host and build every body's record. If that
        fails (for example out of memory), retry without the command and hidden-unit
        histories, then on halves of the batch; a body that still fails gets no record."""
        x_np = mask_np = mass_np = tot_np = act_np = hid_np = None
        try:
            x_np    = self.x.to_numpy()
            mask_np = self.node_mask.to_numpy()
            mass_np = self.mass_f.to_numpy()
            tot_np  = self.tot_mass.to_numpy()
            act_np = self.act.to_numpy() if want_stage2 else None
            hid_np = self.hid.to_numpy() if want_stage2 else None
            out = {}
            for b in body_ids:
                rec = self._episode_measures(
                    b, x_np, mask_np, mass_np, tot_np,
                    act_np=act_np, hid_np=hid_np, fric_stick=self.count_stick)
                rec["distance"] = float(distance[b])
                rec["fitness"] = float(fitness[b])
                if rolling is not None:
                    rec["turns"] = float(rolling["theta"][b])
                    rec["turns_per_plane"] = [float(v) for v in rolling["theta_planes"][b]]
                    rec["abs_turns_per_plane"] = [
                        float(v) for v in rolling["theta_abs_planes"][b]]
                    rec["rolling_penalty"] = float(rolling["penalty"][b])
                    rec["rolling_penalty_mode"] = self.rolling_penalty
                out[b] = rec
            return out
        except Exception as exc:
            del x_np, mask_np, mass_np, tot_np, act_np, hid_np
            gc.collect()
            if want_stage2:
                log.warning("scoring measures failed (%s); retrying without histories", exc)
                return self._reduce_measures(body_ids, distance, fitness, rolling,
                                             want_stage2=False)
            if len(body_ids) > 1:
                mid = len(body_ids) // 2
                lo = self._reduce_measures(body_ids[:mid], distance, fitness, rolling, False)
                hi = self._reduce_measures(body_ids[mid:], distance, fitness, rolling, False)
                return {**lo, **hi}
            log.warning("scoring measures of body %d failed (%s); no record", body_ids[0], exc)
            return {}

    def _episode_measures(self, b, x_np, mask_np, mass_np, tot_np,
                          act_np=None, hid_np=None, fric_stick=False):
        """Measures of body ``b`` from the stored history of the scoring episode.

        Traces at every control step (T_ctrl + 1 entries): ``com_trace`` (mass centre),
        ``mean_height``, ``contact_frac`` (fraction of nodes within their radius of the
        ground), ``foot_slip`` and ``slip_ratio``. Scalars include ``com_disp_axis0``,
        ``mean_slip_ratio``, and over the steady window 4-6 s: ``steady_speed`` (horizontal),
        ``v_slope`` (axis-0 speed by a linear fit), ``L_dir`` (body length along the walking
        direction), ``Fr_L`` = speed^2 / (g L_dir), ``bounce``, ``gait_freq``, ``n_feet``,
        ``duty_factor``. With ``fric_stick``: ``stick_fraction``, the share of node-steps in
        ground contact whose horizontal step is below 1e-6 m. Also extents of the body and
        statistics of the commands and hidden units. Failures in the optional blocks are
        logged and leave the core measures intact."""
        D = self.D
        up = D - 1
        horiz = [d for d in range(D) if d != up]
        sub = self.substeps
        T = self.T_phys
        msk = mask_np[b] > 0
        m = mass_np[b].astype(np.float64)
        tot = float(tot_np[b])
        rad = np.asarray(self.bodies[b].node_radius, np.float32)
        N = mask_np.shape[1]
        rad_full = np.zeros(N, np.float32)
        rad_full[:rad.shape[0]] = rad

        frame_t = np.arange(0, T + 1, sub)
        xb_f = x_np[b][frame_t]
        nodes = xb_f[:, msk, :].astype(np.float64)
        m_act = m[msk]
        rad_act = rad_full[msk]
        n_act = int(msk.sum())

        com_trace = (m_act[None, :, None] * nodes).sum(axis=1) / max(tot, 1e-12)
        com_trace = com_trace.astype(np.float32)

        height = nodes[:, :, up]
        mean_height = height.mean(axis=1).astype(np.float32)

        GROUND = 0.014
        contact = height <= (GROUND + rad_act[None, :] + 1e-4)
        contact_frac = contact.mean(axis=1).astype(np.float32)

        Tc = frame_t.shape[0] - 1
        foot_slip = np.zeros(Tc, np.float32)
        slip_ratio = np.zeros(Tc, np.float32)
        h_nodes = nodes[:, :, horiz]
        h_com = com_trace[:, horiz].astype(np.float64)
        com_step_sum = 0.0
        for c in range(Tc):
            cmask = contact[c]
            step = h_nodes[c + 1] - h_nodes[c]
            hdisp = np.sqrt((step * step).sum(axis=1))
            fs = float(hdisp[cmask].mean()) if cmask.any() else 0.0
            foot_slip[c] = fs
            com_step = float(np.sqrt(((h_com[c + 1] - h_com[c]) ** 2).sum()))
            com_step_sum += com_step
            slip_ratio[c] = fs / (com_step + 1e-9)

        rec = {
            "com_trace":    com_trace,
            "mean_height":  mean_height,
            "contact_frac": contact_frac,
            "foot_slip":    foot_slip,
            "slip_ratio":   slip_ratio,
            "n_active_nodes":    n_act,
            "up_axis":           int(up),
            "substeps":          int(sub),
            "control_dt":        float(sub * self.dt),
            "com_disp_axis0":    float(com_trace[-1, 0] - com_trace[0, 0]),
            "mean_contact_frac": float(contact_frac.mean()),
            "mean_slip_ratio":   float(foot_slip.sum() / (com_step_sum + 1e-9)),
        }

        if fric_stick:
            try:
                EPS_STICK = 1e-6
                xb_full = x_np[b][:, msk, :]
                h_ss = xb_full[:, :, up]
                contact_ss = h_ss <= (GROUND + rad_act[None, :] + 1e-4)
                dh = np.sqrt(((xb_full[1:, :, :][:, :, horiz]
                               - xb_full[:-1, :, :][:, :, horiz]) ** 2)
                             .sum(axis=2))
                cmask_ss = contact_ss[:-1]
                n_contact = int(cmask_ss.sum())
                n_stuck = int((dh[cmask_ss] < EPS_STICK).sum()) if n_contact else 0
                rec["stick_steps"] = n_stuck
                rec["contact_steps"] = n_contact
                rec["stick_fraction"] = (float(n_stuck) / float(n_contact)
                                         if n_contact else 0.0)
            except Exception:
                log.warning("episode measures incomplete for body %d", b, exc_info=True)
        try:
            g = 9.8
            cdt = float(sub * self.dt)
            Tc1 = com_trace.shape[0]
            tsec = np.arange(Tc1, dtype=np.float64) * cdt
            widx = np.where((tsec >= 4.0) & (tsec <= 6.0))[0]
            if widx.size < 3:
                widx = np.arange(max(0, Tc1 - max(3, Tc1 // 3)), Tc1)
            wt = tsec[widx]
            ct = com_trace[widx].astype(np.float64)
            com_vel = (np.diff(com_trace.astype(np.float64), axis=0) / cdt
                       ).astype(np.float32)
            cvel = (np.diff(ct, axis=0) / cdt if widx.size >= 2
                    else np.zeros((1, D), np.float64))
            vmean = cvel.mean(axis=0)
            A = (np.polyfit(wt, ct[:, 0], 1) if widx.size >= 2
                 else np.array([0.0, ct[0, 0]]))
            v_slope = float(A[0])
            vmean_h = vmean[horiz]
            speed = float(np.sqrt((vmean_h ** 2).sum()))
            v_dir = (vmean_h / speed) if speed > 1e-9 else np.zeros(len(horiz))
            midf = int(widx[widx.size // 2])
            nh = nodes[midf][:, horiz].astype(np.float64)
            proj = (nh @ v_dir) if speed > 1e-9 else nh[:, 0]
            L_dir = float(proj.max() - proj.min()) if n_act > 1 else 0.0
            if len(horiz) == 2 and speed > 1e-9:
                perp = np.array([-v_dir[1], v_dir[0]])
                pp = nh @ perp
                L_perp = float(pp.max() - pp.min()) if n_act > 1 else 0.0
            elif len(horiz) > 2 and speed > 1e-9:
                resid = nh - np.outer(proj, v_dir)
                L_perp = (float(np.sqrt((resid ** 2).sum(axis=1)).max() * 2.0)
                          if n_act > 1 else 0.0)
            else:
                L_perp = 0.0
            h_com = float((ct[:, up] - GROUND).mean())
            Fr_L = float(speed ** 2 / (g * L_dir)) if L_dir > 1e-9 else 0.0
            Fr_h = float(speed ** 2 / (g * h_com)) if h_com > 1e-9 else 0.0
            hz = ct[:, up]
            bounce = float(hz.max() - hz.min())
            hpath = float(np.sqrt((np.diff(ct[:, horiz], axis=0) ** 2)
                                  .sum(axis=1)).sum())
            hnet = float(np.sqrt(((ct[-1, horiz] - ct[0, horiz]) ** 2).sum()))
            straightness = float(hnet / (hpath + 1e-9))
            gait_freq = 0.0
            if widx.size >= 4:
                sig = hz - hz.mean()
                spec = np.abs(np.fft.rfft(sig))
                freqs = np.fft.rfftfreq(sig.size, d=cdt)
                if spec.size > 1:
                    k = 1 + int(np.argmax(spec[1:]))
                    gait_freq = float(freqs[k])
            strouhal = float(gait_freq * bounce / speed) if speed > 1e-9 else 0.0
            duty_factor = float(contact[widx].mean())
            airborne_frac = float((contact[widx].sum(axis=1) == 0).mean())
            n_feet = 0
            try:
                arr = body_arrays(self.bodies[b])
                sa, sb, srest = arr["sa"], arr["sb"], arr["srest"]
                active_full = np.where(msk)[0]
                cmask_mid = contact[midf]
                contact_full = set(int(active_full[j]) for j in range(n_act)
                                   if cmask_mid[j])
                if contact_full:
                    adj = {nfi: set() for nfi in contact_full}
                    for si in range(len(sa)):
                        if srest[si] > 0.0:
                            u_, v_ = int(sa[si]), int(sb[si])
                            if u_ in contact_full and v_ in contact_full:
                                adj[u_].add(v_); adj[v_].add(u_)
                    seen = set(); comps = 0
                    for nfi in contact_full:
                        if nfi in seen:
                            continue
                        comps += 1; stack = [nfi]
                        while stack:
                            cur = stack.pop()
                            if cur in seen:
                                continue
                            seen.add(cur)
                            stack.extend(adj[cur] - seen)
                    n_feet = comps
            except Exception:
                n_feet = 0
            rec.update({
                "com_vel":       com_vel,
                "v_slope":       v_slope,
                "v_dir":         v_dir.astype(np.float32),
                "steady_speed":  speed,
                "L_dir":         L_dir,
                "L_perp":        L_perp,
                "h_com":         h_com,
                "Fr_L":          Fr_L,
                "Fr_h":          Fr_h,
                "bounce":        bounce,
                "straightness":  straightness,
                "gait_freq":     gait_freq,
                "strouhal":      strouhal,
                "n_feet":        int(n_feet),
                "duty_factor":   duty_factor,
                "airborne_frac": airborne_frac,
                "steady_window": [int(widx[0]), int(widx[-1])],
            })
        except Exception:
            log.warning("episode measures incomplete for body %d", b, exc_info=True)
        try:
            bmin = nodes.min(axis=1)
            bmax = nodes.max(axis=1)
            bbox_extent = (bmax - bmin).astype(np.float32)
            bbox_diag = np.sqrt((bbox_extent.astype(np.float64) ** 2)
                                .sum(axis=1))
            rec["bbox_extent"] = bbox_extent
            rec["bbox_extent_mean"] = bbox_extent.mean(axis=0).astype(np.float32)
            rec["bbox_extent_max"] = bbox_extent.max(axis=0).astype(np.float32)
            rec["bbox_diag_mean"] = float(bbox_diag.mean())

            def _act_summary(a):
                a = np.asarray(a, np.float64)
                if a.size == 0:
                    return None
                return {
                    "mean":     float(a.mean()),
                    "std":      float(a.std()),
                    "min":      float(a.min()),
                    "max":      float(a.max()),
                    "abs_mean": float(np.abs(a).mean()),
                }

            if act_np is not None:
                ns = int(self.n_springs[b])
                act_b = act_np[b][:, :ns]
                st = _act_summary(act_b)
                if st is not None:
                    rec["act_stats"] = st
                    rec["act_rms"] = np.sqrt((act_b.astype(np.float64) ** 2)
                                             .mean(axis=1)).astype(np.float32)
            if hid_np is not None:
                hid_b = hid_np[b]
                st = _act_summary(hid_b)
                if st is not None:
                    st["sat_frac"] = float((np.abs(hid_b) > 0.99).mean())
                    rec["hid_stats"] = st
        except Exception:
            log.warning("episode measures incomplete for body %d", b, exc_info=True)
        return rec
