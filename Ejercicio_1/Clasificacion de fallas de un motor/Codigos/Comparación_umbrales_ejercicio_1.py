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

# Cálculo de probabilidades (calibrada y sin corregir)
datos["V_cal"] = datos["Vm"] - 0.50
datos["p_cal"] = sigmoid(logit_modelo(datos["T"], datos["V_cal"]))
datos["p_raw"] = sigmoid(logit_modelo(datos["T"], datos["Vm"]))

# Umbral equivalente sobre Vm que reproduce V_cal con umbral 0.50 (z_raw >= 0.40)
u_eq = sigmoid(0.40)  # ≈ 0.5987

# 2. Función para dibujar una matriz de confusión con métricas de mantenimiento
def graficar_matriz_c(ax, df, col_prob, umbral, titulo, cmap="Blues", mostrar_ylabel=True):
    y_true = df["Real"].values
    y_pred = (df[col_prob].values >= umbral).astype(int)

    m_vp = (y_true == 1) & (y_pred == 1)
    m_fn = (y_true == 1) & (y_pred == 0)
    m_fp = (y_true == 0) & (y_pred == 1)
    m_vn = (y_true == 0) & (y_pred == 0)

    vp, fn, fp, vn = m_vp.sum(), m_fn.sum(), m_fp.sum(), m_vn.sum()
    total_fallas = vp + fn
    acc = (vp + vn) / len(df) * 100
    cumple = (fn == 0) and (fp <= 1)
    estado_mant = "CUMPLE criterio" if cumple else "NO CUMPLE criterio"

    matriz = np.array([
        [vp, fn],
        [fp, vn]
    ])

    etiquetas = [
        ["VP", "FN"],
        ["FP", "VN"]
    ]

    ensayos_celda = [
        [df.loc[m_vp, "Ensayo"].tolist(), df.loc[m_fn, "Ensayo"].tolist()],
        [df.loc[m_fp, "Ensayo"].tolist(), df.loc[m_vn, "Ensayo"].tolist()]
    ]

    ax.imshow(matriz, interpolation="nearest", cmap=cmap, vmin=0, vmax=5)

    for i in range(2):
        for j in range(2):
            valor = matriz[i, j]
            tag = etiquetas[i][j]
            ids = ensayos_celda[i][j]
            texto_ids = "E: " + ", ".join(map(str, ids)) if ids else "Ninguno"
            color_txt = "white" if valor >= 3 else "#1a1a1a"

            ax.text(
                j, i,
                f"{tag}\n{valor}\n({texto_ids})",
                ha="center", va="center",
                color=color_txt, fontsize=10.5, fontweight="bold",
                linespacing=1.4
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Falla\n(Alarma ON)", "Normal\n(Alarma OFF)"], fontsize=9.5)
    ax.set_yticklabels(["Falla", "Normal"], fontsize=9.5, rotation=90, va="center")

    ax.set_xlabel("Predicción Controlador", fontsize=10.5, fontweight="bold", labelpad=8)
    if mostrar_ylabel:
        ax.set_ylabel("Estado Real Verificado", fontsize=10.5, fontweight="bold", labelpad=8)

    subtitulo = (
        f"{titulo}\n"
        f"Exactitud: {acc:.1f}% | Fallas: {vp}/{total_fallas} | FP: {fp}\n"
        f"[{estado_mant}]"
    )
    ax.set_title(subtitulo, fontsize=10.5, fontweight="bold", pad=12)

    # Líneas blancas separadoras entre celdas
    ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=3)
    ax.tick_params(which="minor", bottom=False, left=False)

# 3. Imagen 1: Comparación principal del ítem c) (u = 0.50 vs u = 0.46)
fig1, axes1 = plt.subplots(1, 2, figsize=(10.5, 5.2))

graficar_matriz_c(
    axes1[0], datos, "p_cal", 0.50,
    r"Calibrada ($V_{cal}$, $u = 0,50$)",
    cmap="Blues", mostrar_ylabel=True
)
graficar_matriz_c(
    axes1[1], datos, "p_cal", 0.46,
    r"Calibrada ($V_{cal}$, $u = 0,46$ - Recomendado)",
    cmap="Greens", mostrar_ylabel=True
)

fig1.suptitle(
    "Comparación de Umbrales de Alarma (Lectura Calibrada)",
    fontsize=13, fontweight="bold", y=0.95
)
plt.tight_layout()
plt.savefig("item_c_comparacion_umbrales.png", dpi=300, bbox_inches="tight")
plt.show()

# 4. Imagen 2: Los tres escenarios del ítem c) incluyendo umbral equivalente sin calibrar
fig2, axes2 = plt.subplots(1, 3, figsize=(14.5, 5.2))

graficar_matriz_c(
    axes2[0], datos, "p_cal", 0.50,
    r"Calibrada ($V_{cal}$, $u = 0,50$)",
    cmap="Blues", mostrar_ylabel=True
)
graficar_matriz_c(
    axes2[1], datos, "p_cal", 0.46,
    r"Calibrada ($V_{cal}$, $u = 0,46$)",
    cmap="Greens", mostrar_ylabel=False
)
graficar_matriz_c(
    axes2[2], datos, "p_raw", u_eq,
    rf"Sin calibrar ($V_m$, $u_{{eq}} = {u_eq:.4f}$)",
    cmap="Purples", mostrar_ylabel=False
)

fig2.suptitle(
    "Evaluación de Umbrales y Equivalencia sin Calibración",
    fontsize=13.5, fontweight="bold", y=1.0
)
plt.tight_layout()
plt.savefig("item_c_completo_con_equivalencia.png", dpi=300, bbox_inches="tight")
plt.show()
