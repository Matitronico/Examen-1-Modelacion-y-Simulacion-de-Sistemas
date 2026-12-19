import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Datos de los ensayos (Tabla del Ejercicio 1)
datos = pd.DataFrame({
    "Ensayo": [1, 2, 3, 4, 5, 6, 7, 8],
    "T":      [64, 62, 61, 60, 61, 60, 56, 65],
    "Vm":     [4.50, 4.50, 4.25, 4.25, 4.00, 3.75, 4.00, 4.00],
    "Real":   [1, 1, 1, 0, 0, 0, 0, 0]  # 1 = Falla, 0 = Normal
})

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def logit_modelo(T, V):
    return 0.10 * (T - 60.0) + 0.80 * (V - 4.0)

# 2. Cálculos sin corregir y calibrado (offset = +0.50 mm/s)
datos["V_cal"] = datos["Vm"] - 0.50
datos["z_raw"] = logit_modelo(datos["T"], datos["Vm"])
datos["p_raw"] = sigmoid(datos["z_raw"])
datos["z_cal"] = logit_modelo(datos["T"], datos["V_cal"])
datos["p_cal"] = sigmoid(datos["z_cal"])

# 3. Evaluación de escenarios
def evaluar(y_true, probs, umbral, nombre):
    y_pred = (probs >= umbral).astype(int)
    vp = int(((y_true == 1) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    vn = int(((y_true == 0) & (y_pred == 0)).sum())
    acc = (vp + vn) / len(y_true)
    print(f"\n--- {nombre} (umbral = {umbral:.4f}) ---")
    print(f"VP={vp}, FN={fn}, FP={fp}, VN={vn} | Exactitud = {acc*100:.2f}%")
    fn_ids = datos.loc[(y_true == 1) & (y_pred == 0), "Ensayo"].tolist()
    fp_ids = datos.loc[(y_true == 0) & (y_pred == 1), "Ensayo"].tolist()
    print(f"Fallas sin detectar (FN): {fn_ids} | Falsas alarmas (FP): {fp_ids}")

print(datos[["Ensayo", "T", "Vm", "V_cal", "Real", "z_raw", "p_raw", "z_cal", "p_cal"]].to_string(index=False))

evaluar(datos["Real"], datos["p_raw"], 0.50, "Sin corregir (Vm)")
evaluar(datos["Real"], datos["p_cal"], 0.50, "Calibrado (V_cal)")
evaluar(datos["Real"], datos["p_cal"], 0.46, "Calibrado (V_cal) - Recomendado")

tau_eq = sigmoid(0.40)
evaluar(datos["Real"], datos["p_raw"], tau_eq, "Sin corregir con umbral equivalente")

# 4. Gráfica del espacio (T, V_cal) y fronteras de decisión
T_grid = np.linspace(55, 66, 200)
V_frontera_50 = 4.0 - 0.125 * (T_grid - 60.0)
z_46 = np.log(0.46 / 0.54)
V_frontera_46 = 4.0 + (z_46 - 0.10 * (T_grid - 60.0)) / 0.80

plt.figure(figsize=(8, 5))
fallas = datos[datos["Real"] == 1]
normales = datos[datos["Real"] == 0]

plt.scatter(fallas["T"], fallas["V_cal"], c="crimson", marker="X", s=110, label="Real: Falla", zorder=4)
plt.scatter(normales["T"], normales["V_cal"], c="royalblue", marker="o", s=90, label="Real: Normal", zorder=4)

for _, row in datos.iterrows():
    plt.annotate(f"E{int(row['Ensayo'])}", (row["T"] + 0.15, row["V_cal"] + 0.02), fontsize=9)

plt.plot(T_grid, V_frontera_50, "k--", linewidth=1.6, label=r"Frontera $u = 0,50$ ($z=0$)")
plt.plot(T_grid, V_frontera_46, "g-", linewidth=1.8, label=r"Frontera $u = 0,46$ ($z=-0,160$)")

plt.title("Clasificación de Fallas en Espacio Calibrado $(T, V_{cal})$")
plt.xlabel("Temperatura $T$ (°C)")
plt.ylabel("Vibración calibrada $V_{cal}$ (mm/s)")
plt.grid(True, linestyle=":", alpha=0.7)
plt.legend()
plt.tight_layout()
plt.savefig("frontera_ejercicio1.png", dpi=300)
plt.show()
