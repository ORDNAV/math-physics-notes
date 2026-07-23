#!/usr/bin/env python3
"""
Barrier transmission: is the ~0.19 numerical asymptote a solver error, or a
benchmark/convention mismatch?  This script settles it three ways, from the SAME
initial packet:
  (1) exact plane-wave rectangular-barrier T(E0)          [single central energy]
  (2) WKB T(E0)                                           [what the figure *labelled*]
  (3) packet-averaged plane-wave  <T> = Int |g(k)|^2 T(k) dk
  (4) split-step numerical T from an actual TDSE propagation
It runs BOTH width conventions (a = full width 0.5  vs  a = half width => full 1.0)
so you can see which one the simulation matches.

Units: hbar = m = 1, so E = k^2/2.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- physical parameters (from the figure) ----------------
V0   = 5.0
k0   = 2.5            # E0 = k0^2/2 = 3.125
E0   = k0**2/2
sig0 = 1.0           # initial packet:  psi0 ~ exp(-x^2/(2 sig0^2) + i k0 x)
x0   = -10.0         # initial centre

# ---------------- exact rectangular-barrier transmission ----------------
def T_exact(E, V0, W):
    E = np.asarray(E, float)
    T = np.empty_like(E)
    below = E < V0; above = E > V0; eq = ~(below | above)
    k1 = np.sqrt(2*E)
    # E < V0  (tunnelling)
    ka = np.sqrt(2*(V0-E[below]))
    T[below] = 1.0/(1.0 + (V0**2*np.sinh(ka*W)**2)/(4*E[below]*(V0-E[below])))
    # E > V0  (over-barrier resonances)
    q = np.sqrt(2*(E[above]-V0))
    T[above] = 1.0/(1.0 + (V0**2*np.sin(q*W)**2)/(4*E[above]*(E[above]-V0)))
    # E == V0
    if eq.any():
        T[eq] = 1.0/(1.0 + (V0*W**2)/2.0)
    return T

def T_wkb(E, V0, W):
    E = np.asarray(E, float); T = np.ones_like(E)
    below = E < V0
    ka = np.sqrt(2*(V0-E[below])); T[below] = np.exp(-2*ka*W)
    return T

# ---------------- initial packet spectrum |g(k)|^2 ----------------
def packet_spectrum(N=2**16, L=200.0):
    x  = np.linspace(-L/2, L/2, N, endpoint=False); dx = x[1]-x[0]
    psi0 = (np.pi*sig0**2)**-0.25*np.exp(-(x-x0)**2/(2*sig0**2) + 1j*k0*(x-x0))
    k  = 2*np.pi*np.fft.fftfreq(N, d=dx)
    g  = np.fft.fft(psi0)*dx
    gk2 = np.abs(g)**2; gk2 /= np.trapz(gk2, k)
    ks = np.argsort(k)
    return k[ks], gk2[ks]

def packet_avg_T(W):
    k, gk2 = packet_spectrum()
    m = k > 0                      # forward-moving components
    E = k[m]**2/2
    return np.trapz(gk2[m]*T_exact(E, V0, W), k[m]) / np.trapz(gk2[m], k[m])

# ---------------- split-step (Fourier) TDSE propagation ----------------
def split_step_T(W, Lx=160.0, N=2**14, tfin=14.0, dt=2e-3):
    x  = np.linspace(-Lx/2, Lx/2, N, endpoint=False); dx = x[1]-x[0]
    k  = 2*np.pi*np.fft.fftfreq(N, d=dx)
    V  = np.where(np.abs(x) < W/2, V0, 0.0)             # barrier centred at 0, full width W
    psi = (np.pi*sig0**2)**-0.25*np.exp(-(x-x0)**2/(2*sig0**2) + 1j*k0*(x-x0))
    expV = np.exp(-1j*V*dt/2); expK = np.exp(-1j*(k**2/2)*dt)
    nsteps = int(tfin/dt)
    for _ in range(nsteps):
        psi = expV*psi
        psi = np.fft.ifft(expK*np.fft.fft(psi))
        psi = expV*psi
    dens = np.abs(psi)**2
    norm = np.trapz(dens, x)
    xcut = W/2 + 2.0
    T = np.trapz(dens[x >  xcut], x[x >  xcut]) / norm
    R = np.trapz(dens[x < -xcut], x[x < -xcut]) / norm
    return T, R, norm

# ---------------- run both conventions ----------------
print(f"E0 = k0^2/2 = {E0:.4f},  V0 = {V0},  E0/V0 = {E0/V0:.2f}")
print("="*74)
rows=[]
for W, tag in [(0.5, "a=0.5 = FULL width"), (1.0, "a=0.5 = HALF width (full=1.0)")]:
    Tpw  = float(T_exact(np.array([E0]), V0, W)[0])
    Twkb = float(T_wkb(np.array([E0]), V0, W)[0])
    Tavg = packet_avg_T(W)
    Tnum, Rnum, nrm = split_step_T(W)
    rows.append((tag, W, Tpw, Twkb, Tavg, Tnum, Rnum, nrm))
    print(f"\n[{tag}]  barrier full width W = {W}")
    print(f"  exact plane-wave  T(E0)         = {Tpw:.3f}")
    print(f"  WKB               T(E0)         = {Twkb:.3f}   (what the plot labelled 'WKB 0.425')")
    print(f"  packet-averaged   <T>           = {Tavg:.3f}")
    print(f"  split-step numeric T (t={14})   = {Tnum:.3f}   (R={Rnum:.3f}, T+R={Tnum+Rnum:.3f}, norm={nrm:.4f})")

# ---------------- figure ----------------
kk = np.linspace(0.05, 5, 800); EE = kk**2/2
kpk, gk2 = packet_spectrum()
fig, ax = plt.subplots(1, 2, figsize=(13,4.6))
for W, c in [(0.5,"tab:blue"),(1.0,"tab:red")]:
    ax[0].plot(kk, T_exact(EE, V0, W), c=c, label=f"exact T(k), full width {W}")
    ax[0].plot(kk, T_wkb(EE, V0, W), c=c, ls=":", lw=1, label=f"WKB, width {W}")
ax[0].axvline(k0, color="k", ls="--", lw=1, label=f"$k_0={k0}$")
g2n = gk2/gk2.max()*0.9
ax[0].fill_between(kpk[kpk>0], 0, g2n[kpk>0], color="gray", alpha=.25, label="$|g(k)|^2$ (packet)")
ax[0].set_xlim(0,5); ax[0].set_ylim(0,1.02); ax[0].set_xlabel("$k$"); ax[0].set_ylabel("transmission")
ax[0].set_title("Exact vs WKB transmission, with packet spectrum"); ax[0].legend(fontsize=7)

labels=["exact\nplane-wave","WKB","packet-avg\n<T>","split-step\nnumeric"]
xb=np.arange(4); wbar=0.36
for i,(tag,W,Tpw,Twkb,Tavg,Tnum,Rn,nr) in enumerate(rows):
    ax[1].bar(xb+(i-0.5)*wbar, [Tpw,Twkb,Tavg,Tnum], wbar, label=f"full width {W}")
ax[1].axhline(0.19, color="green", ls="--", lw=1, label="figure numeric ~0.19")
ax[1].axhline(0.425, color="orange", ls=":", lw=1, label="figure 'WKB' line 0.425")
ax[1].set_xticks(xb); ax[1].set_xticklabels(labels, fontsize=8)
ax[1].set_ylabel("transmission"); ax[1].set_title("Which benchmark matches the simulation?")
ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig("barrier_transmission_check.png", dpi=130)
print("\nsaved: barrier_transmission_check.png")

# ---------------- bonus: numerically verify the general parameter-shift coeffs ----------------
def gen_psr_first_deriv_coeffs(R):
    mu = np.arange(1, 2*R+1)
    shifts = (2*mu-1)*np.pi/(2*R)                 # in theta-space
    coeffs = (-1.0)**(mu-1)/(4*R*np.sin((2*mu-1)*np.pi/(4*R))**2)
    return shifts, coeffs
print("\n[self-test] general parameter-shift first-derivative rule, exact on all |m|<=R:")
for R in (1,2,3,12):
    sh, co = gen_psr_first_deriv_coeffs(R)
    th = 0.7
    ok = True
    for m in range(R+1):
        f  = lambda t: np.cos(m*t) + 0.3*np.sin(m*t)
        fp = lambda t: -m*np.sin(m*t) + 0.3*m*np.cos(m*t)
        approx = np.sum(co*f(th+sh))
        ok &= abs(approx - fp(th)) < 1e-9
    print(f"  R={R:2d}: exact for all m<=R ? {ok}   (uses {2*R} evaluations)")
