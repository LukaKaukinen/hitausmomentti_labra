#%%
import numpy as np
import matplotlib.pyplot as plt
import scienceplots
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import linregress

plt.style.use(["science", "notebook", "grid"])


g = 9.81          
r = 0.010        
dr = 0.001       
r_akseli = 0.005  
dm = 0.0005       



#Valoportti datat
def lataa(tiedosto):
    df = pd.read_csv(tiedosto, sep=";", decimal=",")
    df.columns = ["t", "portti", "theta", "omega", "alpha"]
    df = df.dropna(subset=["omega"])
    return df["t"].values, df["omega"].values

#60g pudotuksen datat sekä vapaat datat
t_60, w_60 = lataa("hitausmomentti60g.csv")
t_v, w_v = lataa("vastusvoimat.csv")


#MMitatut datat (kuva oli vain aikaisemmin otetuista pisteistä muttei koko data tiedostoa)
data = {
    0.020: [1.414, 1.409, 1.466, 1.476, 1.445],
    0.040: [3.083, 3.104, 3.175, 3.141, 3.126],
    0.060: [4.739, 4.834, 4.819, 4.829, 4.783],
    0.080: [6.397, 6.422, 6.416, 6.484, 6.435],
    0.100: [8.392, 8.793, 8.951, 8.812, 8.611, 9.006, 8.900, 8.885, 9.377, 8.563]
}

#Ka ja keskivirhe
massat = np.array(list(data.keys()))
keskarit = np.array([np.mean(arvot) for arvot in data.values()])
keskivirhe = np.array([np.std(arvot, ddof=1) / np.sqrt(len(arvot)) for arvot in data.values()])


#suoran funktio
def lineaarinen(t, a, w0):
    return w0 + a * t


#60g sovitus
t_huippu = t_60[np.argmax(w_60)]
valinta_60 = t_60 < t_huippu - 0.25
popt_60, pcov_60 = curve_fit(lineaarinen, t_60[valinta_60], w_60[valinta_60], p0=[5.0, 0.0])

#virhekäryrät
virhe_60 = np.std(w_60[valinta_60] - lineaarinen(t_60[valinta_60], *popt_60), ddof=len(popt_60))
print("60 g esimerkki: alpha =", popt_60[0], "+-", np.sqrt(pcov_60[0, 0]))


#Vastusvoima hidastus
valinta_v = t_v <= 50
popt_v, pcov_v = curve_fit(lineaarinen, t_v[valinta_v], w_v[valinta_v], p0=[-0.2, 14.0])
virhe_v = np.std(w_v[valinta_v] - lineaarinen(t_v[valinta_v], *popt_v), ddof=len(popt_v))
print("Hidastuminen: dw/dt =", popt_v[0], "+-", np.sqrt(pcov_v[0, 0]))


#Hitausmomentin määritys ja jätetään 100g data tuloksista ulos
sovitus = massat <= 0.080
tulos = linregress(massat[sovitus], keskarit[sovitus])
k, dk = tulos.slope, tulos.stderr
b, db = tulos.intercept, tulos.intercept_stderr

J_koe = g * r / k
dJ_koe = J_koe * np.sqrt((dk / k)**2 + (dr / r)**2)

M_f = -b * J_koe
M_f_hid = J_koe * abs(popt_v[0])
F_f = M_f / r

print(f"k = {k:.2f} +- {dk:.2f} rad s^-2 kg^-1, b = {b:.3f} +- {db:.3f} rad/s^2")
print(f"J_koe = ({J_koe*1e3:.2f} +- {dJ_koe*1e3:.2f})e-3 kg m^2")
print(f"M_f (vakiotermi) = {M_f*1e4:.2f}e-4 N m")
print(f"M_f (hidastuminen) = {M_f_hid*1e4:.2f}e-4 N m")
print(f"F_f = {F_f*1e3:.1f} mN")

#Virhesuorat
xp = np.mean(massat[sovitus])
yp = np.mean(keskarit[sovitus])
xx = np.linspace(0, 0.11, 100)
y_fit = b + k * xx
y_yla = yp + (k + dk) * (xx - xp)
y_ala = yp + (k - dk) * (xx - xp)


#kuvaaja 1
fig, axs = plt.subplots(1, 2, figsize=(15, 7))

#60g
sovite_60 = lineaarinen(t_60[valinta_60], *popt_60)
axs[0].plot(t_60, w_60, color="blue", label="mittausdata")
axs[0].plot(t_60[valinta_60], sovite_60, "r--", label="curve_fit sovitus")
axs[0].plot(t_60[valinta_60], sovite_60 + virhe_60, "k:", lw=1, label=r"virhekäyrät $\pm\sigma$")
axs[0].plot(t_60[valinta_60], sovite_60 - virhe_60, "k:", lw=1)
axs[0].set_title("Kulmanopeus 60 g punnuksella")
axs[0].set_xlabel(r"t $[\mathrm{s}]$")
axs[0].set_ylabel(r"$\omega$ $[\mathrm{rad/s}]$")
axs[0].legend(loc="best", fontsize=8)

#vapaa
sovite_v = lineaarinen(t_v[valinta_v], *popt_v)
axs[1].plot(t_v, w_v, color="blue", label="mittausdata")
axs[1].plot(t_v[valinta_v], sovite_v, "r--", label="curve_fit sovitus")
axs[1].plot(t_v[valinta_v], sovite_v + virhe_v, "k:", lw=1, label=r"virhekäyrät $\pm\sigma$")
axs[1].plot(t_v[valinta_v], sovite_v - virhe_v, "k:", lw=1)
axs[1].set_title("Vapaa hidastuminen ilman punnusta")
axs[1].set_xlabel(r"t $[\mathrm{s}]$")
axs[1].set_ylabel(r"$\omega$ $[\mathrm{rad/s}]$")
axs[1].legend(loc="best", fontsize=8)

plt.tight_layout()
plt.savefig("Figure_1.pdf")
plt.show()


#tokan kuvaajan formatointi
fig, ax = plt.subplots(figsize=(8, 6))

ax.errorbar(massat[sovitus] * 1e3, keskarit[sovitus], xerr=dm * 1e3, yerr=keskivirhe[sovitus],
            fmt="o", color="blue", capsize=5, label="mitatut pisteet (20–80 g)")
ax.errorbar(massat[~sovitus] * 1e3, keskarit[~sovitus], xerr=dm * 1e3, yerr=keskivirhe[~sovitus],
            fmt="s", color="orange", capsize=5, label="100 g (ei mukana sovituksessa)")
ax.plot(xx * 1e3, y_fit, color="red",
        label=rf"sovitus, $k = {k:.1f} \pm {dk:.1f}$ $\mathrm{{rad\,s^{{-2}}\,kg^{{-1}}}}$")
ax.plot(xx * 1e3, y_yla, "--", color="gray", label="virhesuorat")
ax.plot(xx * 1e3, y_ala, "--", color="gray")
ax.set_title("Kulmakiihtyvyys punnuksen massan funktiona")
ax.set_xlabel(r"m $[\mathrm{g}]$")
ax.set_ylabel(r"$\alpha$ $[\mathrm{rad/s^2}]$")
ax.legend(loc="best", fontsize=9)

plt.tight_layout()
plt.savefig("Figure_2.pdf")
plt.show()


#teoreettinen hitausmomentti
M = 0.480         
m_akseli = 0.186  

osat = {
    "varsi":       (3.0, 15.0,  0.0,  0.0),
    "ylapalkki":   (6.0,  3.0, -4.5,  6.0),
    "keskipalkki": (3.0,  3.0, -3.0,  0.0)
}

A = sum(w * h for w, h, _, _ in osat.values())
J_kappale = 0.0
for nimi, (w, h, xc, yc) in osat.items():
    mi = M * (w * h) / A
    J_cm = mi * ((w * 1e-2)**2 + (h * 1e-2)**2) / 12
    steiner = mi * (xc**2 + yc**2) * 1e-4
    J_kappale += J_cm + steiner

J_akseli = 0.5 * m_akseli * r_akseli**2
J_teoria = J_kappale + J_akseli
print(f"J_kappale = {J_kappale:.4e}, J_akseli = {J_akseli:.2e}, J_teoria = {J_teoria:.4e} kg m^2")