import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Datos de los ensayos (Ejercicio 1)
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

# Cálculos sin corregir y calibrado
datos["V_cal"] = datos["Vm"] - 0.50
datos["p_raw"] = sigmoid(logit_modelo(datos["T"], datos["Vm"]))
datos["p_cal"] = sigmoid(logit_modelo(datos["T"], datos["V_cal"]))

# 2. Función para dibujar una matriz de confusión rotulada en un eje (ax)
def graficar_matriz(ax, df, col_prob, umbral, titulo, cmap="Blues"):
    y_true = df["Real"].values
    y_pred = (df[col_prob].values >= umbral).astype(int)

    # Máscaras de cada celda
    m_vp = (y_true == 1) & (y_pred == 1)
    m_fn = (y_true == 1) & (y_pred == 0)
    m_fp = (y_true == 0) & (y_pred == 1)
    m_vn = (y_true == 0) & (y_pred == 0)

    matriz = np.array([
        [m_vp.sum(), m_fn.sum()],
        [m_fp.sum(), m_vn.sum()]
    ])

    etiquetas = [
        ["VP", "FN"],
        ["FP", "VN"]
    ]

    ensayos_celda = [
        [df.loc[m_vp, "Ensayo"].tolist(), df.loc[m_fn, "Ensayo"].tolist()],
        [df.loc[m_fp, "Ensayo"].tolist(), df.loc[m_vn, "Ensayo"].tolist()]
    ]

    acc = (m_vp.sum() + m_vn.sum()) / len(df) * 100

    # Mapa de calor con escala fija [0, 5] para comparación visual justa
    im = ax.imshow(matriz, interpolation="nearest", cmap=cmap, vmin=0, vmax=5)

    # Anotaciones dentro de cada celda
    for i in range(2):
        for j in range(2):
            valor = matriz[i, j]
            tag = etiquetas[i][j]
            ids = ensayos_celda[i][j]
            texto_ids = "E: " + ", ".join(map(str, ids)) if ids else "Ninguno"

            # Color de texto adaptable al fondo
            color_txt = "white" if valor >= 3 else "#1a1a1a"

            ax.text(
                j, i,
                f"{tag}\n{valor}\n({texto_ids})",
                ha="center", va="center",
                color=color_txt, fontsize=11, fontweight="bold",
                linespacing=1.4
            )

    # Bordes divisorios limpios entre celdas
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Falla\n(Alarma ON)", "Normal\n(Alarma OFF)"], fontsize=10)
    ax.set_yticklabels(["Falla", "Normal"], fontsize=10, rotation=90, va="center")

    ax.set_xlabel("Predicción Controlador", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("Estado Real Verificado", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title(f"{titulo}\nExactitud = {acc:.1f}%", fontsize=11.5, fontweight="bold", pad=12)

    # Cuadrícula blanca entre celdas
    ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=3)
    ax.tick_params(which="minor", bottom=False, left=False)

# 3. Figura para Ítem b): Sin corregir vs Calibrada (umbral 0.50)
fig1, axes1 = plt.subplots(1, 2, figsize=(10.5, 4.8))
graficar_matriz(axes1[0], datos, "p_raw", 0.50, r"Lectura sin corregir ($V_m$, $u= 0,50$)", cmap="Oranges")
graficar_matriz(axes1[1], datos, "p_cal", 0.50, r"Lectura calibrada ($V_{cal}$, $u = 0,50$)", cmap="Blues")

fig1.suptitle("Efecto de la Calibración en las Matrices de Confusión", fontsize=13, fontweight="bold", y=0.95)
plt.tight_layout()
plt.savefig("matrices_confusion_item_b.png", dpi=300, bbox_inches="tight")
plt.show()

# 4. Figura para Ítem c): Comparación de umbrales 0.50 vs 0.46 (calibrada)
fig2, axes2 = plt.subplots(1, 2, figsize=(10.5, 4.8))
graficar_matriz(axes2[0], datos, "p_cal", 0.50, r"Calibrada con umbral $\tau = 0,50$", cmap="Blues")
graficar_matriz(axes2[1], datos, "p_cal", 0.46, r"Calibrada con umbral $\tau = 0,46$ (Recomendado)", cmap="Greens")

fig2.suptitle("Comparación de Umbrales de Alarma (Lectura Calibrada)", fontsize=13, fontweight="bold", y=0.95)
plt.tight_layout()
plt.savefig("matrices_confusion_item_c.png", dpi=300, bbox_inches="tight")
plt.show()
