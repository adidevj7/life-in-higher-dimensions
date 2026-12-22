"""The inner loop: train every brain of a batch by gradient descent through the simulation.

Methods (Inner loop: learning); Supplementary S5. One learning step is one full episode
recorded on Taichi's tape, the backward pass through it, and one normalised momentum step
(``optimiser.py``) per body. The step count is 400 in the reported runs.

Fitness during learning is the episode's distance (minus the rolling penalty in the
rolling-penalised runs). The weights of each body's best episode are kept ("best of 400":
the brain before the update of the step whose episode was best, which can be the starting
brain). After learning, those best weights are scored in one extra episode
(``scoring.py``), and that episode's fitness becomes the organism's fitness.

Note on the values recorded during learning: the backward pass of the tape resets the stored
start position of the mass centre (``cx0``) to zero, so each learning episode's "distance"
(the curve, and the best value returned) is the final mass-centre x, i.e. the true distance
plus the body's start x. This was so in the reported runs and is kept. It does not change the
gradients or which episode is best; the extra scoring episode runs without the tape and
measures the true distance.

Cautious first steps of an inherited brain: a child that starts from its parent's trained
weights and whose first episode already reaches ``cautious_gate`` (0.5) of the parent's
fitness takes its first ``cautious_steps`` (25) steps at ``cautious_factor`` (0.1) times the
step length. For a negative parent fitness P the threshold is ``P - (1 - gate) |P|``.
"""
import logging
import math

import numpy as np
import taichi as ti

log = logging.getLogger(__name__)


class Training:
    """Mixin of ``Simulator``: the learning loop."""

    def _cautious_setup(self, inherited, parent_fitness, cautious_steps, cautious_factor,
                        cautious_gate):
        """Check the arguments; True if any body may take cautious steps."""
        self.last_cautious = None
        on = int(cautious_steps) > 0 and inherited is not None \
            and any(bool(w) for w in inherited)
        if not on:
            return False
        if len(inherited) != self.B:
            raise ValueError(f"inherited has length {len(inherited)}, batch has {self.B}")
        if float(cautious_gate) > 0.0:
            if parent_fitness is None or len(parent_fitness) != self.B:
                raise ValueError("cautious_gate > 0 needs parent_fitness for every body")
        if float(cautious_factor) <= 0.0:
            raise ValueError(f"cautious_factor must be > 0 (got {cautious_factor})")
        return True

    def _cautious_decide(self, fitness0, inherited, parent_fitness, cautious_gate):
        """After the first episode: body b steps cautiously if it inherited its brain and its
        first fitness is at least the gate threshold (gate <= 0: always). Sets and returns
        ``self.last_cautious`` (0/1 per body)."""
        gate = float(cautious_gate)
        pol = []
        for b in range(self.B):
            ok = bool(inherited[b])
            if ok and gate > 0.0:
                P = float(parent_fitness[b])
                thr = (gate * P) if P >= 0.0 else (P - (1.0 - gate) * (-P))
                ok = fitness0[b] >= thr
            pol.append(1 if ok else 0)
        self.last_cautious = pol
        return pol

    def train(self, learning_steps=400, step_length=0.025, momentum=0.9, *,
              inherited=None, parent_fitness=None, cautious_steps=25, cautious_factor=0.1,
              cautious_gate=0.5, extra_scoring_episode=True, log_every=0):
        """Train every brain of the batch.

        learning_steps         episodes (and updates) per brain (400)
        step_length            length of every update in weight space (0.025)
        momentum               momentum of the normalised steps (0.9; must be > 0)
        inherited              per body, True if its brain was inherited from a parent
        parent_fitness         per body, the parent's fitness (for the cautious gate)
        cautious_steps, cautious_factor, cautious_gate   see the module docstring
        extra_scoring_episode  score the best weights in one more episode; the measures are
                               left in ``self.last_scoring`` (dict body -> measures)
        log_every              log progress every this many steps (0: never)

        Returns ``{b: (best_fitness, brain_blob, curve)}``: the best learning fitness, the
        best weights as a ``torch.save`` blob, and the fitness of every learning episode.
        The organism's fitness is ``self.last_scoring[b]["fitness"]``, not best_fitness.
        After the call, the device weights are those of the extra scoring episode (the best
        weights) if it ran, else those after the last update."""
        self.last_scoring = None
        B = self.B
        nx = self.n_extra
        beta = float(momentum)
        if beta <= 0.0:
            raise ValueError("momentum must be > 0 (the reported runs use 0.9)")
        cautious_on = self._cautious_setup(inherited, parent_fitness, cautious_steps,
                                           cautious_factor, cautious_gate)

        best_disp = [-1e30] * B
        curves    = [[] for _ in range(B)]

        # the starting weights are the first "best"
        self.imp_f.from_numpy(np.ones(B, np.int32))
        self._opt_capture_k()
        self.uW1.fill(0); self.ub1.fill(0)
        self.uW2.fill(0); self.ub2.fill(0)
        for i in range(nx):
            self.uW1x[i].fill(0)
            self.ub1x[i].fill(0)

        for it in range(learning_steps):
            self.loss[None] = 0.0
            if self.command_change_penalty > 0:
                self.command_change_acc.fill(0)
            if self.jerk_penalty > 0:
                self.jerk_motion_acc.fill(0)
            self._zero_turn_accumulators()
            with ti.ad.Tape(loss=self.loss):
                self.rollout()

            raw_disp = self.read_distances()
            theta = self._read_turns()
            fit = self._selection_fitness(raw_disp, theta)

            if cautious_on and it == 0:
                self._cautious_decide(fit, inherited, parent_fitness, cautious_gate)

            self._opt_gsq_k()
            gsq = self.gsq_f.to_numpy()

            ginv = np.zeros(B, np.float32)
            imp  = np.zeros(B, np.int32)
            for b in range(B):
                if np.isfinite(gsq[b]):
                    gnorm = math.sqrt(float(gsq[b])) + 1e-9
                    ginv[b] = 1.0 / gnorm
                if fit[b] > best_disp[b]:
                    best_disp[b] = fit[b]
                    imp[b] = 1
                curves[b].append(round(fit[b], 5))

            # keep the weights that produced this episode before updating them
            self.imp_f.from_numpy(imp)
            self._opt_capture_k()

            self.ginv_f.from_numpy(ginv)
            self._opt_mom_u_k(beta)
            usq = self.usq_f.to_numpy()
            step = np.zeros(B, np.float32)
            for b in range(B):
                if ginv[b] > 0.0:
                    lrc_b = step_length
                    if cautious_on and self.last_cautious[b] and it < cautious_steps:
                        lrc_b = step_length * cautious_factor
                    step[b] = lrc_b / (math.sqrt(float(usq[b])) + 1e-9)
            self.step_f.from_numpy(step)
            self._opt_mom_step_k()

            if log_every and (it % log_every == 0 or it == learning_steps - 1):
                log.info("step %3d  mean distance %+.4f  best %+.4f  max %+.4f", it,
                         sum(raw_disp) / B, max(best_disp), max(raw_disp))

        bw = self._best_brain_arrays()
        if extra_scoring_episode:
            try:
                self.last_scoring = self._extra_scoring_episode(bw)
            except Exception as exc:          # a failed scoring leaves last_scoring None
                log.warning("extra scoring episode failed: %s", exc)
                self.last_scoring = None
        return {b: (float(best_disp[b]), self.brain_blob(b, *bw), curves[b])
                for b in range(B)}
