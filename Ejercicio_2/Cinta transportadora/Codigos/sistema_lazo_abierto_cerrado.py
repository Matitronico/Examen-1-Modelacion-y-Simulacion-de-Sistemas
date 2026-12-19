import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# ==============================================================================
# 1. PARÁMETROS DEL SISTEMA Y CONTROLADOR PID (EJERCICIO 2)
# ==============================================================================
J_eq = 0.40       # Inercia equivalente [kg·m^2]
b_nom = 0.08      # Amortiguamiento viscoso nominal [N·m·s/rad]
r = 0.12          # Radio del tambor [m]

w_ref = 15.0      # Velocidad angular de referencia [rad/s]
u_la = b_nom * w_ref  # Torque nominal en lazo abierto = 1.2 Nm
T_L_val = 1.2     # Perturbación de carga escalón [Nm]
t_dist = 4.0      # Instante de aplicación de la carga [s]

# Ganancias PID obtenidas por asignación de polos dobles en s = -2.5 rad/s
Kp = 2.12
Ki = 2.75
Kd = 0.04
tau_f = 0.02      # Constante de filtro derivativo (N = 50 rad/s)

t_span = (0.0, 25.0)
t_eval = np.linspace(t_span[0], t_span[1], 10001)

def carga_TL(t, activar=True):
    return T_L_val if (activar and t >= t_dist) else 0.0

# ==============================================================================
# 2. MODELOS DINÁMICOS PARA INTEGRACIÓN NUMÉRICA
# ==============================================================================
def sim_lazo_abierto(b_eq=b_nom, con_carga=True):
    def ode(t, y):
        w = y[0]
        TL = carga_TL(t, con_carga)
        dw = (u_la - TL - b_eq * w) / J_eq
        return [dw]
    sol = solve_ivp(ode, t_span, [0.0], t_eval=t_eval, method="RK45", max_step=0.005)
    w = sol.y[0]
    u = np.full_like(t_eval, u_la)
    return w, u

def sim_pid_filtrado(b_eq=b_nom, con_carga=True, deriv_sobre_medicion=False):
    """
    Estados: y = [w, z_i, x_f]
      - w   : velocidad angular [rad/s]
      - z_i : integral del error [rad]
      - x_f : estado del filtro derivativo de primer orden
    Para filtro D(s) = Kd*s / (tau_f*s + 1) aplicado a señal v(t):
      dx_f/dt = (v - x_f) / tau_f,  u_d = (Kd / tau_f) * (v - x_f)
    """
    def ode(t, y):
        w, z_i, x_f = y
        e = w_ref - w
        v_d = -w if deriv_sobre_medicion else e
        dx_f = (v_d - x_f) / tau_f
        u_d = (Kd / tau_f) * (v_d - x_f)
        u = Kp * e + Ki * z_i + u_d
        TL = carga_TL(t, con_carga)
        dw = (u - TL - b_eq * w) / J_eq
        return [dw, e, dx_f]

    sol = solve_ivp(ode, t_span, [0.0, 0.0, 0.0], t_eval=t_eval, method="Radau", max_step=0.005)
    w, z_i, x_f = sol.y
    e = w_ref - w
    v_d = -w if deriv_sobre_medicion else e
    u = Kp * e + Ki * z_i + (Kd / tau_f) * (v_d - x_f)
    return w, u

# ==============================================================================
# 3. EJECUCIÓN DE SIMULACIONES Y CÁLCULO DE MÉTRICAS
# ==============================================================================
w_la_sin, u_la_sin = sim_lazo_abierto(con_carga=False)
w_la_con, u_la_con = sim_lazo_abierto(con_carga=True)

w_pid_sin, u_pid_sin = sim_pid_filtrado(con_carga=False, deriv_sobre_medicion=False)
w_pid_con, u_pid_con = sim_pid_filtrado(con_carga=True, deriv_sobre_medicion=False)
w_pid2_con, u_pid2_con = sim_pid_filtrado(con_carga=True, deriv_sobre_medicion=True)

def metricas_escalon(t, w, ref=15.0):
    t10 = t[np.argmax(w >= 0.10 * ref)]
    t90 = t[np.argmax(w >= 0.90 * ref)]
    tr = t90 - t10
    w_max = np.max(w)
    tp = t[np.argmax(w)]
    mp = max(0.0, (w_max - ref) / ref * 100.0)
    fuera = np.where(np.abs(w - ref) > 0.02 * ref)[0]
    ts = t[fuera[-1]] if len(fuera) > 0 else 0.0
    ess = ref - w[-1]
    return tr, ts, mp, tp, ess

tr_la, ts_la, mp_la, _, ess_la_sin = metricas_escalon(t_eval, w_la_sin)
tr_pid, ts_pid, mp_pid, tp_pid, ess_pid_sin = metricas_escalon(t_eval, w_pid_sin)

# Métricas ante perturbación (t >= 4 s)
mask_d = t_eval >= t_dist
t_d = t_eval[mask_d]
w_pid_d = w_pid_con[mask_d]
idx_min = np.argmin(w_pid_d)
dw_max = w_pid_d[idx_min] - w_ref
t_min = t_d[idx_min]
fuera_d = np.where(np.abs(w_pid_d - w_ref) > 0.02 * w_ref)[0]
t_rec = (t_d[fuera_d[-1]] - t_dist) if len(fuera_d) > 0 else 0.0

print("=== RESUMEN CUANTITATIVO (VERIFICACIÓN NUMÉRICA) ===")
print(f"Lazo Abierto (sin carga): tr={tr_la:.2f} s | ts(2%)={ts_la:.2f} s | Mp={mp_la:.2f}% | ess={ess_la_sin:.3f} rad/s")
print(f"Lazo Abierto (con carga): w(4s)={w_la_con[t_eval==4.0][0]:.2f} rad/s | w_final={w_la_con[-1]:.3f} rad/s | ess={w_ref-w_la_con[-1]:.2f} rad/s")
print(f"PID Filtrado (sin carga): tr={tr_pid:.2f} s | ts(2%)={ts_pid:.2f} s | Mp={mp_pid:.2f}% (tp={tp_pid:.2f} s) | ess={ess_pid_sin:.4f} rad/s")
print(f"PID Filtrado (con carga): dw_max={dw_max:.3f} rad/s ({dw_max/w_ref*100:.2f}%) en t={t_min:.2f} s | t_rec(2%)={t_rec:.2f} s | ess={w_ref-w_pid_con[-1]:.5f} rad/s")

# Polos del sistema filtrado (3er orden)
poly_f = [J_eq * tau_f, J_eq + Kd + (b_nom + Kp) * tau_f, b_nom + Kp + Ki * tau_f, Ki]
print("Polos PID filtrado:", np.roots(poly_f))

# ==============================================================================
# 4. FIGURA 1: COMPARACIÓN DE VELOCIDAD ANGULAR Y LINEAL (LAZO ABIERTO VS PID)
# ==============================================================================
fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 7.2), sharex=True)

# Panel superior: velocidad angular
ax1.axhline(w_ref, color="black", linestyle=":", linewidth=1.3, label=r"Referencia $\omega_{ref} = 15$ rad/s")
ax1.axhspan(w_ref * 0.98, w_ref * 1.02, color="green", alpha=0.10, label=r"Banda $\pm 2\%$")
ax1.axvline(t_dist, color="crimson", linestyle="--", linewidth=1.3, label=r"Carga $T_L = 1,2$ Nm ($t = 4$ s)")

ax1.plot(t_eval, w_la_sin, color="gray", linestyle="--", linewidth=1.6, label="Lazo abierto (sin carga)")
ax1.plot(t_eval, w_la_con, color="darkorange", linewidth=2.0, label="Lazo abierto (con carga $T_L$)")
ax1.plot(t_eval, w_pid_con, color="royalblue", linewidth=2.2, label="Lazo cerrado PID filtrado (con carga $T_L$)")

ax1.set_ylabel(r"Velocidad angular $\omega(t)$ [rad/s]", fontsize=10.5, fontweight="bold")
ax1.set_title("Ejercicio 2: Desempeño Comparativo — Lazo Abierto vs. Controlador PID", fontsize=12.5, fontweight="bold")
ax1.set_ylim(-0.5, 18.0)
ax1.grid(True, linestyle=":", alpha=0.7)
ax1.legend(loc="lower right", fontsize=9, ncol=2)

# Panel inferior: velocidad lineal v_c = r * w
ax2.axhline(r * w_ref, color="black", linestyle=":", linewidth=1.3, label=r"$v_{c,ref} = 1,80$ m/s")
ax2.axvline(t_dist, color="crimson", linestyle="--", linewidth=1.3)
ax2.plot(t_eval, r * w_la_con, color="darkorange", linewidth=2.0, label="Lazo abierto (con carga)")
ax2.plot(t_eval, r * w_pid_con, color="royalblue", linewidth=2.2, label="Lazo cerrado PID (con carga)")

ax2.set_xlabel("Tiempo $t$ [s]", fontsize=10.5, fontweight="bold")
ax2.set_ylabel(r"Velocidad lineal $v_c(t)$ [m/s]", fontsize=10.5, fontweight="bold")
ax2.set_xlim(0, 15)
ax2.set_ylim(-0.1, 2.2)
ax2.grid(True, linestyle=":", alpha=0.7)
ax2.legend(loc="lower right", fontsize=9.5)

plt.tight_layout()
plt.savefig("ej2_respuesta_velocidad.png", dpi=300, bbox_inches="tight")
plt.show()

# ==============================================================================
# 5. FIGURA 2: ESFUERZO DE CONTROL u(t) Y ERROR e(t)
# ==============================================================================
fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 6.8), sharex=True)

ax1.axvline(t_dist, color="crimson", linestyle="--", linewidth=1.2, label=r"Carga $T_L = 1,2$ Nm ($t=4$ s)")
ax1.plot(t_eval, u_la_con, color="darkorange", linestyle="--", linewidth=1.8, label="Lazo abierto ($u_0 = 1,2$ Nm)")
ax1.plot(t_eval, u_pid_con, color="royalblue", linewidth=2.0, label=r"PID clásico filtrado ($\tau_f = 0,02$ s)")
ax1.plot(t_eval, u_pid2_con, color="seagreen", linewidth=1.8, linestyle="-.", label="PID derivada sobre medición (sin kick)")
ax1.set_ylabel("Torque motor $u(t)$ [Nm]", fontsize=10.5, fontweight="bold")
ax1.set_title("Esfuerzo de Control y Error de Seguimiento ante Carga Externa", fontsize=12.5, fontweight="bold")
ax1.set_ylim(0, 35)
ax1.grid(True, linestyle=":", alpha=0.7)
ax1.legend(loc="upper right", fontsize=9)

ax2.axhline(0.0, color="black", linewidth=1.0)
ax2.axvline(t_dist, color="crimson", linestyle="--", linewidth=1.2)
ax2.plot(t_eval, w_ref - w_la_con, color="darkorange", linewidth=2.0, label="Error Lazo Abierto")
ax2.plot(t_eval, w_ref - w_pid_con, color="royalblue", linewidth=2.0, label="Error Lazo Cerrado PID")
ax2.set_xlabel("Tiempo $t$ [s]", fontsize=10.5, fontweight="bold")
ax2.set_ylabel(r"Error $e(t) = \omega_{ref} - \omega(t)$ [rad/s]", fontsize=10.5, fontweight="bold")
ax2.set_xlim(0, 12)
ax2.grid(True, linestyle=":", alpha=0.7)
ax2.legend(loc="upper right", fontsize=9.5)

plt.tight_layout()
plt.savefig("ej2_torque_error.png", dpi=300, bbox_inches="tight")
plt.show()

# ==============================================================================
# 6. FIGURA 3: MAPA DE POLOS Y ANÁLISIS DE SENSIBILIDAD A b_eq (±30%)
# ==============================================================================
fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))

# Panel izquierdo: Mapa de polos
ax1.axvline(0, color="black", linewidth=1.2)
ax1.axhline(0, color="black", linewidth=1.0)
ax1.scatter([-0.2], [0], marker="x", s=130, color="darkorange", linewidths=2.5, label="Polo Lazo Abierto ($s = -0,2$)")
ax1.scatter([-2.5], [0], marker="x", s=150, color="royalblue", linewidths=2.8, label="Polos dobles PID ideal ($s_{1,2} = -2,5$)")
ax1.annotate("  Polo LA\n  (-0,2)", (-0.2, 0.12), color="darkorange", fontsize=9.5, fontweight="bold")
ax1.annotate("Polos LC (doble)\n(-2,5)", (-2.5, 0.18), ha="center", color="royalblue", fontsize=9.5, fontweight="bold")
ax1.set_xlim(-3.5, 0.6)
ax1.set_ylim(-1.2, 1.2)
ax1.set_xlabel("Parte Real $\sigma$ [rad/s]", fontsize=10.5, fontweight="bold")
ax1.set_ylabel("Parte Imaginaria $j\omega$ [rad/s]", fontsize=10.5, fontweight="bold")
ax1.set_title("Ubicación de Polos Dominantes en el Plano $s$", fontsize=11.5, fontweight="bold")
ax1.grid(True, linestyle=":", alpha=0.7)
ax1.legend(loc="lower left", fontsize=8.8)

# Panel derecho: Sensibilidad a variación de ±30% en b_eq (sin carga)
for factor, estilo, etiq in [(0.7, "--", "-30%"), (1.0, "-", "Nominal"), (1.3, ":", "+30%")]:
    w_la_v, _ = sim_lazo_abierto(b_eq=b_nom * factor, con_carga=False)
    w_pid_v, _ = sim_pid_filtrado(b_eq=b_nom * factor, con_carga=False)
    ax2.plot(t_eval, w_la_v, color="darkorange", linestyle=estilo, linewidth=1.7, label=f"LA ($b_{{eq}}$ {etiq})")
    ax2.plot(t_eval, w_pid_v, color="royalblue", linestyle=estilo, linewidth=1.8, label=f"PID ($b_{{eq}}$ {etiq})")

ax2.axhline(w_ref, color="black", linestyle=":", linewidth=1.0)
ax2.set_xlim(0, 20)
ax2.set_xlabel("Tiempo $t$ [s]", fontsize=10.5, fontweight="bold")
ax2.set_ylabel(r"Velocidad angular $\omega(t)$ [rad/s]", fontsize=10.5, fontweight="bold")
ax2.set_title(r"Sensibilidad frente a Variaciones de $\pm 30\%$ en $b_{eq}$", fontsize=11.5, fontweight="bold")
ax2.grid(True, linestyle=":", alpha=0.7)
ax2.legend(loc="lower right", fontsize=8, ncol=2)

plt.tight_layout()
plt.savefig("ej2_polos_y_sensibilidad.png", dpi=300, bbox_inches="tight")
plt.show()
