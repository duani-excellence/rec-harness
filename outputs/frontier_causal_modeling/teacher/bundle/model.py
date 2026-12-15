import math
import numpy as np


def _xy(s):
    return np.asarray(s['p'], dtype=float)[:, :2] * 1000.0 - np.array([480.0, 0.0])


def _tilt(s, n):
    q = np.asarray(s['q'], dtype=float)[:n]
    return 2000.0 * np.column_stack((q[:, 0]*q[:, 2]+q[:, 1]*q[:, 3], q[:, 2]*q[:, 3]-q[:, 0]*q[:, 1]))


def _arm(r):
    return 0.020 * (2.0 * np.cumsum(r, axis=1) - r)


def _intact(s, n):
    if n <= 0:
        return True
    z = np.asarray(s['p'], dtype=float)[:n, 2]
    if np.max(np.abs(z - (0.20 + 0.04*np.arange(n)))) > 0.014:
        return False
    edges = set((int(e[0]), int(e[1])) for e in s['supports'])
    return bool(s['table'][0]) and all((j, j+1) in edges for j in range(1, n))


def _ridge(x, y, prior, sd, noise):
    p = np.asarray(prior, dtype=float)
    if len(y) == 0:
        return p.copy()
    x = np.asarray(x, dtype=float).reshape(-1, len(p))
    y = np.asarray(y, dtype=float).reshape(-1)
    sd = np.asarray(sd, dtype=float)
    a = x * sd[None, :]
    b = y - x @ p
    scale = np.broadcast_to(np.asarray(noise, dtype=float), y.shape)
    u = np.zeros(len(p))
    for j in range(4):
        e = (b-a@u)/scale
        w = 1.0/(scale*scale*np.sqrt(1.0+(e/2.0)**2))
        u = np.linalg.solve(np.eye(len(p)) + (a.T*w)@a, a.T@(w*b))
    return p + sd*u


def _sig(x):
    return 1.0/(1.0+np.exp(-np.clip(x, -35.0, 35.0)))


def _geom(x):
    n = x.shape[1]
    count = np.arange(n, 0, -1, dtype=float)[None, :, None]
    d = np.zeros_like(x)
    d[:, 1:] = x[:, 1:] - x[:, :-1]
    half = 20.0 - 0.5*np.abs(d)
    moment = np.cumsum(x[:, ::-1], axis=1)[:, ::-1] - count*(x-0.5*d)
    f = moment / np.maximum(half, 6.5)**2
    load = np.max(np.abs(moment)/count + 20.0-half, axis=(1, 2))
    return f, load


class TaskModel:
    def __init__(self):
        self.mod = np.array([0.0, 122.0, 105.0, 87.0, 70.0, 59.0, 57.0])
        self.base = np.array([0.0, 130.0, 116.0, 91.0, 72.0, 61.0, 58.0])
        self.slip = np.array([0.0, .00825, .0157, .0219, .0269, .0312, .035])
        self.duration = np.array([0.0, 0.0, 6.1, 5.9, 6.35, 6.0])
        self.clock = np.array([[1.0, 1.15], [1.0, 1.15], [1.03, 1.65], [1.03, 1.24], [1.0, 1.12], [1.0, 1.16]])
        self.origin = np.zeros((6, 2))
        self.land = np.zeros((6, 9))
        self.scatter = np.array([.24, .22, .25, .29, .43, .55])
        rng = np.random.default_rng(17419)
        z = rng.normal(size=(16, 6, 5))
        self.noise = np.concatenate((z, -z), axis=0)
        self.noise[:, :, 2] = .75*self.noise[:, :1, 2] + .45*self.noise[:, :, 2]
        m = 192
        self.bank = np.column_stack((rng.normal(20.05, .65, m), rng.normal(19.35, .85, m), rng.uniform(30., 63., m), rng.uniform(6.5, 12., m), rng.normal(19.8, 1.9, m), rng.uniform(19.0, 30.5, m), rng.uniform(6.0, 16.0, m), rng.uniform(0., 1., m), rng.uniform(.0, .055, m), rng.uniform(.0, 1., m)))
        self.bank[::9, 4] = 30.0
        self.bank[::7, 5] = 38.0
        self.bank[::6, 2] = 85.0
        self.weight = np.ones(m)/m

    def _field(self, x):
        n = x.shape[1]
        f, load = _geom(x)
        k = self.mod[n:0:-1].copy()
        k[0] = self.base[n]
        r = np.clip(np.cumsum(f*k[None, :, None], axis=1), -120., 120.)
        c = self.slip[n:0:-1].copy()
        c[0] = 0.0
        v = np.cumsum(r*c[None, :, None], axis=1)
        return r, _arm(r), v, load

    def _fit_mechanics(self, frames):
        bx = [[] for j in range(7)]
        by = [[] for j in range(7)]
        mx = [[] for j in range(7)]
        my = [[] for j in range(7)]
        sx = [[] for j in range(7)]
        sy = [[] for j in range(7)]
        for s, n in frames:
            if n < 2:
                continue
            p = _xy(s)[:n][None, :, :]
            f = _geom(p)[0][0]
            r = _tilt(s, n)
            w = np.asarray(s['w'], dtype=float)[:n]
            omega = 1000.0*np.column_stack((w[:, 1], -w[:, 0]))
            vel = 1000.0*np.asarray(s['v'], dtype=float)[:n, :2] - _arm(omega[None, :, :])[0]
            if np.max(np.abs(r)) > 65.0:
                continue
            bx[n].extend(f[0].tolist())
            by[n].extend(r[0].tolist())
            for j in range(1, n):
                a = n-j
                mx[a].extend(f[j].tolist())
                my[a].extend((r[j]-r[j-1]).tolist())
                sx[a].extend(r[j].tolist())
                sy[a].extend((vel[j]-vel[j-1]).tolist())
        for j in range(1, 7):
            self.base[j] = np.clip(_ridge(bx[j], by[j], [self.base[j]], [6.0], .20)[0], .82*self.base[j], 1.18*self.base[j])
            self.mod[j] = np.clip(_ridge(mx[j], my[j], [self.mod[j]], [7.0], .22)[0], .82*self.mod[j], 1.18*self.mod[j])
            self.slip[j] = np.clip(_ridge(sx[j], sy[j], [self.slip[j]], [.07*self.slip[j]], .012)[0], .88*self.slip[j], 1.12*self.slip[j])

    def _free(self, p, factor):
        i = p.shape[1]
        if i == 1:
            return p.copy(), p.copy(), np.zeros_like(p), np.zeros(len(p)), np.zeros_like(p)
        r0, u0, v0, l0 = self._field(p)
        dt = self.duration[i]*factor[:, None, None]
        h = p + dt*v0
        for j in range(4):
            r, u, v, l = self._field(h)
            h = np.clip(p-u0+u+dt*(.56*v0+.44*v), -90., 90.)
        r, u, v, l = self._field(h)
        return h, p-u0, h-u-p+u0, np.maximum(l0, l), r

    def _landmat(self, i, a, src):
        b = len(a)
        x = np.zeros((b, 2, 9))
        x[:, 0, 0] = 1.0
        x[:, 1, 1] = 1.0
        z = np.clip(a[:, 2], -12., 32.)
        x[:, 0, 2] = z
        x[:, 1, 3] = z
        x[:, :, 4] = a[:, :2]
        x[:, :, 5] = np.clip(src-self.origin[i], -14., 14.)
        x[:, :, 6] = np.clip((src-self.origin[i])[:, ::-1], -14., 14.)
        return x

    def _fit_steps(self, samples):
        offsets = np.array([[-4.05, -2.90], [-3.67, .08], [-2.65, 2.78], [-.98, .39], [-.12, .10], [.32, -.37]])
        dz = [.05, .10, .075, .035, -.025, -.02]
        rc = [0., .047, .081, .087, .076, .090]
        vc = [0., .40, .55, .62, .73, .82]
        for i in range(6):
            prior = np.array([offsets[i, 0], offsets[i, 1], dz[i], 0., 0., 0., 0., rc[i], vc[i]])
            self.land[i] = prior
            rows = samples[i]
            if not rows:
                continue
            p = np.stack([v[0] for v in rows])
            out = np.stack([v[1] for v in rows])
            a = np.stack([v[2] for v in rows])
            src = np.stack([v[3] for v in rows])
            r, u, v, l = self._field(out)
            if i >= 2:
                h, old, drift, risk, rh = self._free(p, np.ones(len(p)))
                target = out[:, :i]-old-u[:, :i]
                reg = np.stack((drift, v[:, :i]), axis=-1)
                err = .035+.055*np.abs(target)+.025*np.abs(u[:, :i])
                ab = _ridge(reg.reshape(-1, 2), target.reshape(-1), self.clock[i], [.095, .36], err.reshape(-1))
                self.clock[i] = np.clip(ab, [.78, .45], [1.26, 2.4])
            x = self._landmat(i, a, src)
            x[:, :, 7] = r[:, i]
            x[:, :, 8] = v[:, i]
            y = out[:, i]-a[:, :2]
            sd = [.55, .55, .043, .032, .024, .014, .009, .018, .24]
            if i == 0:
                sd[7] = .001
                sd[8] = .001
            beta = _ridge(x.reshape(-1, 9), y.reshape(-1), prior, sd, self.scatter[i]*.85)
            beta[4] = np.clip(beta[4], -.07, .07)
            beta[7] = np.clip(beta[7], 0., .145)
            beta[8] = np.clip(beta[8], .0, 1.45)
            self.land[i] = beta
            residual = np.abs(y-x@beta).reshape(-1)
            if len(rows) >= 5:
                self.scatter[i] = np.clip(.65*self.scatter[i]+.35*1.48*np.median(residual), .15, .95)

    def _terminal(self, x):
        d = np.abs(x[:, 1:]-x[:, :-1])
        dr = np.max(np.sqrt(np.sum(d*d, axis=2)), axis=1)
        di = np.max(d, axis=(1, 2))
        rr = np.max(np.sqrt(np.sum(x*x, axis=2)), axis=1)
        ri = np.max(np.abs(x), axis=(1, 2))
        r, u, v, l = self._field(x)
        speed = np.max(np.sqrt(np.sum(v*v, axis=2)), axis=1)
        speed = np.maximum(speed, np.max(np.abs(r), axis=(1, 2))*.125)
        return np.column_stack((dr, di, rr, ri, speed))

    def _roll(self, state, intervention):
        a = np.asarray(intervention, dtype=float)
        start = int(state['k'])-1
        src = _xy(state)
        b = len(self.noise)
        p = np.repeat(src[None, :start], b, axis=0)
        load = np.zeros(b)
        miss = np.zeros(b)
        impact = np.zeros(b)
        high = 0.0
        low = 0.0
        for i in range(start, 6):
            eps = self.noise[:, i]
            act = np.repeat(a[i:i+1], b, axis=0)
            source = np.repeat(src[i:i+1], b, axis=0)
            mat = self._landmat(i, act, source)
            beta = self.land[i]
            z = float(a[i, 2])
            spread = self.scatter[i]+.011*abs(z)+.009*np.max(np.abs(a[i, :2]))
            new = act[:, :2]+mat@beta+spread*eps[:, :2]
            high = max(high, z)
            low = max(low, -z)
            if i == 0:
                p = new[:, None, :]
                continue
            factor = np.clip(1.0+.055*eps[:, 2]+.029*eps[:, 3], .78, 1.25)
            h, old, drift, early, rh = self._free(p, factor)
            load = np.maximum(load, early)
            gap = np.max(np.abs(new-h[:, -1]-.020*rh[:, -1]), axis=1)
            miss = np.maximum(miss, gap)
            impact = np.maximum(impact, gap+.030*max(z, 0.)*np.minimum(gap/16., 1.))
            pre = old + self.clock[i, 0]*drift
            tau = self.clock[i, 1]*np.clip(1.0+.07*eps[:, 4]+.035*eps[:, 2], .72, 1.32)
            q = np.concatenate((h, new[:, None, :]), axis=1)
            for j in range(5):
                r, u, v, l = self._field(q)
                q[:, :i] = pre+u[:, :i]+tau[:, None, None]*v[:, :i]
                q[:, i] = new+beta[7]*r[:, i]+beta[8]*v[:, i]
                q = np.clip(q, -100., 100.)
            load = np.maximum(load, _geom(q)[1])
            p = q
        terminal = self._terminal(p)
        return np.column_stack((load, miss, impact, np.full(b, high), np.full(b, low), terminal))

    def _gates(self, f):
        bank = self.bank
        a = f[:, 0:1]
        miss = f[:, 1:2]+(f[:, 2:3]-f[:, 1:2])*bank[None, :, 8]/.030
        survive = _sig((bank[None, :, 0]-a)/.52)*_sig((bank[None, :, 1]-miss)/.56)
        survive *= _sig((bank[None, :, 2]-f[:, 3:4])/3.0)*_sig((bank[None, :, 3]-f[:, 4:5])/.88)
        pair = f[:, 6:7]+bank[None, :, 7]*(f[:, 5:6]-f[:, 6:7])
        radius = f[:, 8:9]+bank[None, :, 9]*(f[:, 7:8]-f[:, 8:9])
        finish = _sig((bank[None, :, 4]-pair)/.43)*_sig((bank[None, :, 5]-radius)/.67)
        finish *= _sig((bank[None, :, 6]-f[:, 9:10])/1.12)
        return survive, finish

    def fit(self, training_data):
        frames = []
        samples = [[] for i in range(6)]
        sources = [[] for i in range(6)]
        for rec in training_data:
            s = rec['state']
            a = np.asarray(rec['intervention'], dtype=float)
            start = int(s['k'])-1
            for i in range(start, 6):
                sources[i].append(_xy(s)[i])
            if _intact(s, start):
                frames.append((s, start))
                if start == 1:
                    samples[0].append((np.empty((0, 2)), _xy(s)[:1], a[0], np.zeros(2)))
            prev = s
            nprev = start
            for frame in rec['trajectory']:
                n = int(frame['k'])
                if _intact(frame, n):
                    frames.append((frame, n))
                    if n == nprev+1 and _intact(prev, nprev):
                        samples[n-1].append((_xy(prev)[:nprev], _xy(frame)[:n], a[n-1], _xy(prev)[n-1]))
                prev = frame
                nprev = n
        for i in range(6):
            if sources[i]:
                self.origin[i] = np.median(np.stack(sources[i]), axis=0)
        self._fit_mechanics(frames)
        self._fit_steps(samples)
        logs = np.zeros(len(self.bank))
        for rec in training_data:
            f = self._roll(rec['state'], rec['intervention'])
            survival, finish = self._gates(f)
            y = float(rec['y'])
            traj = rec['trajectory']
            intact = bool(traj) and int(traj[-1]['k']) == 6 and _intact(traj[-1], 6)
            ps = np.mean(survival, axis=0)
            logs += .68*np.log(.025+.95*(ps if intact else 1.-ps))
            if intact:
                obs = self._terminal(_xy(traj[-1])[None, :, :])
                measured = np.concatenate((np.zeros((1, 5)), obs), axis=1)
                pt = self._gates(measured)[1][0]
                logs += .90*np.log(.018+.964*(pt if y else 1.-pt))
            pred = np.mean(survival*finish, axis=0)
            logs += .33*np.log(.025+.95*(pred if y else 1.-pred))
        weights = np.exp(logs-np.max(logs))
        self.weight = .985*weights/np.sum(weights)+.015/len(weights)
        return self

    def predict(self, state, intervention):
        start = int(state['k'])-1
        if not _intact(state, start):
            return 0.0
        f = self._roll(state, intervention)
        s, t = self._gates(f)
        p = np.mean(s*t, axis=0) @ self.weight
        return float(np.clip(.003+.991*p, 0., 1.))

    def predict_effect(self, state, reference, alternative):
        return float(self.predict(state, alternative)-self.predict(state, reference))


def _action_features(plans):
    a = np.asarray(plans, dtype=float)
    xy = a[:, :, :2]/13.0
    z = a[:, :, 2:3]/22.0
    delta = xy[:, 1:]-xy[:, :-1]
    together = xy[:, 1:]*xy[:, :-1]
    total = np.cumsum(xy[:, ::-1], axis=1)[:, ::-1]/np.arange(6, 0, -1)[None, :, None]
    parts = [xy, .55*np.abs(xy), .88*z, .38*np.abs(z), .54*delta, .36*np.abs(delta), .68*together, .48*xy*z, .44*total]
    return np.concatenate([v.reshape(len(a), -1) for v in parts], axis=1)


def _dist(x):
    n = np.sum(x*x, axis=1)
    return np.maximum(n[:, None]+n[None, :]-2.*(x@x.T), 0.)


def select_experiments(training_data, candidates, count):
    model = TaskModel().fit(training_data)
    nc = len(candidates)
    if count <= 0:
        return []
    plans = list(candidates)+[r['intervention'] for r in training_data]
    n = len(plans)
    scene = np.zeros((6, 3))
    scene[:, :2] = (model.origin+np.array([480., 0.]))/1000.
    scene[:, 2] = .199854
    state = {'k': 1, 'p': scene.tolist()}
    geom = []
    probs = []
    uncertain = []
    for a in plans:
        f = model._roll(state, a)
        s, t = model._gates(f)
        joint = s*t
        per = np.mean(joint, axis=0)
        p = float(per@model.weight)
        disagreement = float(np.sqrt(np.sum(model.weight*(per-p)**2)))
        motion = float(np.std(joint@model.weight))
        sm = float(np.mean(s, axis=0)@model.weight)
        tm = float(np.mean(t, axis=0)@model.weight)
        median = np.median(f, axis=0)
        g = np.array([median[0]/20., median[1]/20., median[3]/28., median[4]/10., median[5]/20., median[7]/23., median[9]/7., sm, tm, p])
        geom.append(np.clip(g, 0., 1.65))
        probs.append(p)
        uncertain.append(2.7*p*(1.-p)+.60*disagreement+.40*motion+.14*sm*(1.-sm))
    probs = np.asarray(probs)
    uncertain = np.asarray(uncertain)
    action = _action_features(plans)
    geom = np.asarray(geom)
    da = _dist(action)
    dg = _dist(geom)
    ka = np.exp(-da/3.4)
    kg = np.exp(-dg/.86)
    normalized = action/np.maximum(np.sqrt(np.sum(action*action, axis=1, keepdims=True)), 1.)
    kernel = .43*ka+.27*kg+.17*ka*kg+.13*(normalized@normalized.T)
    cov = kernel.copy()
    for j in range(nc, n):
        col = cov[:, j].copy()
        cov -= np.outer(col, col)/(.42+max(float(cov[j, j]), 0.))
    active = np.ones(nc, dtype=bool)
    chosen = []
    represented = np.max(ka[:nc, nc:], axis=1) if n > nc else np.zeros(nc)
    pairbonus = np.zeros(nc)
    actions = np.asarray(plans, dtype=float)
    for step in range(min(count, nc)):
        gain = np.maximum(np.diag(cov)[:nc], 0.)
        coverage = 1.-represented
        utility = uncertain[:nc]
        explore = step % 4 == 2
        if explore:
            score = (.69+.42*utility)*np.log1p(gain/.23)+.22*coverage
        else:
            score = (.31+1.08*utility)*np.log1p(gain/.25)+.10*coverage
        if step % 4 == 3:
            score += .37*pairbonus
        else:
            score += .07*pairbonus
        score += .045*np.mean(ka[:nc, :nc], axis=1)
        score[~active] = -1.e12
        j = int(np.argmax(score))
        chosen.append(j)
        active[j] = False
        col = cov[:, j].copy()
        cov -= np.outer(col, col)/(.25+max(float(cov[j, j]), 0.))
        represented = np.maximum(represented, ka[:nc, j])
        changed = np.sum(np.any(np.abs(actions[:nc]-actions[j]) > 1.e-7, axis=2), axis=1)
        contrast = np.exp(-.75*np.maximum(changed-1, 0))*(.3+.7*np.abs(probs[:nc]-probs[j]))
        contrast *= np.minimum(1., np.sqrt(da[:nc, j])/.55)
        pairbonus = np.maximum(.88*pairbonus, contrast)
    return chosen
