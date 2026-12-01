"""Обработка резонансов напряжения. Единицы таблиц — кГц, В, мкс."""
from decimal import Decimal
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lab_utils import RAW_DIR, PROC_DIR, FIG_DIR, TexResults, read_params, tex_num, write_processed

P = read_params()
ROOT3 = np.sqrt(3)
GAIN = P["voltage_limit"] / ROOT3
COLORS = {1: "#144c78", 7: "#b24c22"}
MARKS = {1: "o", 7: "s"}
tex = TexResults()


def raw(name):
    df = pd.read_csv(RAW_DIR / (name + ".csv"), comment="#", dtype=str)
    for col in df.columns.drop("n"):
        decimals = df[col].map(lambda v: float(Decimal(1).scaleb(Decimal(v).as_tuple().exponent)))
        df[col + "_u"] = decimals / ROOT3
        df[col] = df[col].astype(float)
    df["n"] = df.n.astype(int)
    return df


def number(v, places):
    return f"{v:.{places}f}".replace(".", "{,}")


def brackets(f, y, f0, levels):
    """Ближайшая к центру пара на каждой стороне главного резонанса."""
    pairs = []
    for side, target in zip((-1, 1), levels):
        candidates = np.flatnonzero((y[:-1]-target)*(y[1:]-target) <= 0)
        candidates = [i for i in candidates if side*((f[i]+f[i+1])/2-f0) > 0]
        if not candidates:
            return None
        i = min(candidates, key=lambda i: abs((f[i]+f[i+1])/2-f0))
        pairs.extend([i, i+1])
    return np.array(pairs)


def widths(df, row, phase=False, scale=1):
    f = df.f_kHz.to_numpy()
    a = df["div" if phase else "U2_V"].to_numpy()
    ordinates = 0.002*f*a*scale if phase else a
    levels = (0.25, 0.75) if phase else [row.U2_V/np.sqrt(2)]*2
    ix = brackets(f, ordinates, row.f_kHz, levels)
    if ix is None:
        return None
    def calculate(v):
        fs, values = v[:4]+v[11], v[4:8]
        f0, peak, gain = v[8]+v[11], v[9], v[10]
        if phase:
            values = 0.002*fs*values*scale*(1+gain)
            target = np.array([0.25, 0.75])
        else:
            target = np.full(2, peak/np.sqrt(2))
        bounds = fs[::2]+(target-values[::2])*np.diff(fs.reshape(2,2), axis=1).ravel()/(values[1::2]-values[::2])
        width = bounds[1]-bounds[0]
        return np.array([*bounds, width, f0/width])
    v = np.r_[f[ix], a[ix], row.f_kHz, row.U2_V, 0., 0.]
    u = np.r_[df.f_kHz_u.to_numpy()[ix], df["div_u" if phase else "U2_V_u"].to_numpy()[ix],
              row.f_kHz_u, row.U2_V_u, GAIN if phase else 0., P["freq_limit"]/1000/ROOT3]
    # Полный якобиан: напряжение нормировки и масштаб развёртки общие для обеих границ.
    gradients = []
    for i, delta in enumerate(u):
        step = np.zeros_like(v)
        step[i] = 1e-6 * max(1., abs(v[i]))
        gradients.append((calculate(v+step)-calculate(v-step)) * delta/(2*step[i]))
    return calculate(v), np.linalg.norm(gradients, axis=0)


def panel(ax, x, y, ux, uy, n):
    ax.errorbar(x, y, xerr=ux, yerr=uy, fmt=MARKS[n], ms=3.4, capsize=2, lw=.7,
                color=COLORS[n], mfc="white", label=f"$C_{n}$", zorder=3)


def save(fig, name):
    fig.savefig(FIG_DIR / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def run():
    PROC_DIR.mkdir(exist_ok=True, parents=True)
    FIG_DIR.mkdir(exist_ok=True, parents=True)
    res, amp, phase = map(raw, ("resonance", "amplitude", "phase"))
    res = res.set_index("n")
    q = res.U2_V / res.U1_V
    qrel = np.sqrt(2*GAIN**2 + (res.U2_V_u/res.U2_V)**2 + (res.U1_V_u/res.U1_V)**2)
    res["Q"], res["uQ"] = q, q*qrel
    res["C_rel"] = (res.f_kHz.iloc[0]/res.f_kHz)**2
    res["R_over_L_kHz"] = 2*np.pi*res.f_kHz/q
    res["loss_percent_max"] = 100*P["loss_tangent_max"]*q
    write_processed(res.reset_index(), "resonance.csv")
    tex.add_text("resrows", r" \\ ".join(
        " & ".join([str(n), number(r.f_kHz,2),number(r.U2_V,2 if n==7 else 3),
                    tex_num(r.Q,r.uQ),number(r.C_rel,3),number(r.R_over_L_kHz,2),
                    number(r.loss_percent_max,2)]) for n,r in res.iterrows()))
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True,"grid.alpha":.18,"pdf.fonttype":42})
    fig, (absolute, normalized) = plt.subplots(1,2,figsize=(7.1,2.85),layout="constrained")
    fig_ph, axph = plt.subplots(figsize=(6.3,2.8),layout="constrained")
    output = []
    for n in (1,7):
        r = res.loc[n]
        am = amp[amp.n==n].sort_values("f_kHz")
        ph = phase[phase.n==n].sort_values("f_kHz")
        x, y = am.f_kHz/r.f_kHz, am.U2_V/r.U2_V
        uf = np.hypot(am.f_kHz_u, P["freq_limit"]/1000/ROOT3)
        panel(absolute,am.f_kHz,am.U2_V,uf,np.hypot(am.U2_V_u,am.U2_V*GAIN),n)
        panel(normalized,x,y,np.hypot(am.f_kHz_u,x*r.f_kHz_u)/r.f_kHz,
              np.hypot(am.U2_V_u, y*r.U2_V_u)/r.U2_V,n)
        scale = P["phase_scale"]
        delay = ph["div"]*scale
        phi = .002*ph.f_kHz*delay
        uphi = np.sqrt((phi*GAIN)**2+(.002*ph.f_kHz*scale*ph.div_u)**2
                        +(.002*delay*np.hypot(ph.f_kHz_u,P["freq_limit"]/1000/ROOT3))**2)
        panel(axph,ph.f_kHz/r.f_kHz,phi,np.hypot(ph.f_kHz_u,ph.f_kHz/r.f_kHz*r.f_kHz_u)/r.f_kHz,uphi,n)
        methods = [("A", widths(am, r)), ("P", widths(ph, r, True, scale))]
        if n == 7:
            methods.append(("H", widths(ph, r, True, 2*scale)))
        for tag, outcome in methods:
            if outcome is None:
                continue
            val, err = outcome
            for key, value, sigma in zip(("lo","hi","width","q"),val,err):
                tex.add(f"{tag}{n}{key}",value,sigma)
            tex.add(f"{tag}{n}rel",100*err[-1]/val[-1],sig=2)
            output.append([n,tag,*val,*err])
        # Неподогнанная теоретическая линия с Q по ширине АЧХ.
        qa = widths(am,r)[0][-1]
        xx = np.linspace(.87,1.14,500)
        response = 1/np.hypot(1-xx**2,xx/qa)/qa
        absolute.plot(r.f_kHz*xx,r.U2_V*response,color=COLORS[n],lw=.95)
        normalized.plot(xx,response,color=COLORS[n],lw=.95)
        axph.plot(xx,.5+np.arctan(qa*(xx-1/xx))/np.pi,color=COLORS[n],lw=.95)
    absolute.set(xlabel="Частота, кГц",ylabel="$U_C$, В",ylim=(0,5.6))
    normalized.set(xlabel="$f/f_0$",ylabel="$U_C/U_C(f_0)$",xlim=(.947,1.052),ylim=(.42,1.16))
    normalized.axhline(1/np.sqrt(2),ls="--",lw=.8,color=".4")
    axph.set(xlabel="$f/f_0$",ylabel=r"$\psi_C/\pi$",ylim=(0,1.02))
    for level in (.25,.5,.75):
        axph.axhline(level,color=".45",ls="--",lw=.6)
    for ax in (absolute,normalized,axph):
        ax.legend(loc="best",ncol=2)
    save(fig,"amplitude")
    save(fig_ph,"phase")
    write_processed(pd.DataFrame(output,columns=["n","method","lo_kHz","hi_kHz","width_kHz","Q",
                   "u_lo","u_hi","u_width","uQ"]), "widths.csv")
    fig, ax = plt.subplots(figsize=(5.9,2.4),layout="constrained")
    ax.errorbar(res.f_kHz,res.R_over_L_kHz,xerr=np.hypot(res.f_kHz_u,.001/ROOT3),
                yerr=res.R_over_L_kHz*np.hypot(qrel,res.f_kHz_u/res.f_kHz),
                fmt="o",mfc="white",color=COLORS[1],ms=4,capsize=2,lw=.8)
    ax.axhline(res.R_over_L_kHz.mean(),color=".35",lw=.8)
    ax.set(xlabel="$f_0$, кГц",ylabel=r"$R_\Sigma/L$, $10^3$ с$^{-1}$",
           xlim=(.6*res.f_kHz.loc[7],34),ylim=(0,12))
    save(fig,"loss")
    # Сводка в порядке возрастания частоты с сохранением разрядности журнала.
    groups = []
    for source in ("amplitude", "phase"):
        original = pd.read_csv(RAW_DIR / (source + ".csv"), comment="#", dtype=str)
        for n in ("1","7"):
            group = original[original.n == n].sort_values("f_kHz", key=pd.to_numeric)
            groups.append(group.drop(columns="n").to_numpy())
    rows = [" & ".join(value.replace(".", "{,}") for values in line for value in values)
            for line in zip(*groups, strict=True)]
    tex.add_text("journal", r" \\ ".join(rows))
    tex.save()


if __name__ == "__main__":
    run()
