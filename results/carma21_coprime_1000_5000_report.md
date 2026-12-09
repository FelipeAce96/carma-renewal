# CARMA(2,1) con región de parámetros sin cancelaciones

## Diseño y motivo

Se repitió el experimento de CARMA(2,1) con 500 trayectorias independientes
por conductor y tamaño `n=1000,5000`. La verdad es
`(a1,a2,b0)=(0.8,0.15,0.08)`, con varianza de Lévy 2 para Poisson compuesto
y 0.5 para Variance Gamma. Los tiempos tienen gaps exponenciales de tasa
1. Se mantuvieron la simulación de Euler (`delta=0.01`), la malla de
frecuencias adaptativa en `[-20,20]`, las semillas y los límites originales.
El cálculo del periodograma usa `finufft`.

El rectángulo de búsqueda anterior incluía parámetros que cancelaban una
raíz de `a(z)` con `b(z)=z+b0`. Se reemplazó por

```text
Theta = [0.2,2] × [0.02,0.6] × [0.01,0.5]
        intersectado con {a2 - a1*b0 + b0² >= 0.02}.
```

Es una región compacta, estable y sin raíces comunes en **ninguno** de sus
puntos. La verdad tiene `a(-0.08)=0.0924`, por lo que permanece en su
interior. El margen 0.02 es una elección de diseño, no una constante del
paper. El estimador aplica la restricción tanto a evolución diferencial
como al refinamiento SLSQP, y valida que la solución devuelta sea admisible.

## Recuperación de parámetros

Cada celda muestra media (RMSE) sobre las 500 réplicas.

| Conductor | n | a1, verdad 0.8 | a2, verdad 0.15 | b0, verdad 0.08 | Varianza, verdad 2 o 0.5 |
|---|---:|---:|---:|---:|---:|
| Poisson compuesto | 1000 | 0.791 (0.142) | 0.180 (0.099) | 0.110 (0.114) | 1.908 (0.450) |
| Poisson compuesto | 5000 | 0.800 (0.067) | 0.153 (0.035) | 0.082 (0.040) | 1.994 (0.213) |
| Variance Gamma | 1000 | 0.799 (0.150) | 0.183 (0.101) | 0.113 (0.121) | 0.483 (0.122) |
| Variance Gamma | 5000 | 0.799 (0.064) | 0.158 (0.038) | 0.086 (0.043) | 0.497 (0.053) |

Los 2.000 ajustes terminan con `success=True`. El menor valor de
`a(-b0)` fue 0.021047, 0.051439, 0.020000 y 0.044079, respectivamente,
en el orden de la tabla. Solo un ajuste quedó sobre el nuevo margen. Los
ajustes próximos a un límite rectangular fueron 108, 8, 116 y 11; ese
indicador no cuenta el nuevo límite curvo.

En comparación pareada con las salidas anteriores, a `n=5000` ningún
ajuste cambia más de 0.01 en alguno de los cuatro parámetros, y ninguno
de los ajustes antiguos infringía el nuevo margen. A `n=1000`, cuatro
ajustes por conductor cambian más de 0.01; solo uno de los anteriores,
en Variance Gamma, infringía el margen. Las diferencias adicionales
pueden surgir del cambio de optimización local (SLSQP frente a L-BFGS-B)
y de la trayectoria numérica de la búsqueda; la simulación y las semillas
son iguales.

## Diagnóstico de normalidad

El Teorema 1(i) concierne a `sqrt(n)*(theta_hat-theta_0)` con
`theta=(a1,a2,b0)`. En la corrida restringida a `n=5000`, las asimetrías
de `a1,a2,b0` fueron `(0.16,0.85,0.92)` para Poisson compuesto y
`(0.26,1.05,1.31)` para Variance Gamma. Las pruebas marginales de
normalidad de `a2` y `b0` siguen dando `p<4e-14`. La Q-Q conjunta, basada
en distancias de Mahalanobis con covarianza empírica, tiene cuantil 99 %
de 14.61 y 15.49 frente a 11.34 de una `chi²(3)`. Esto describe colas
todavía más pesadas a `n=5000`; no refuta la convergencia asintótica.

La restricción corrige la objeción formal sobre raíces comunes para este
experimento, pero no explica la asimetría de tamaño finito. Siguen
pendientes el control del error de Euler y de la integral truncada, la
covarianza sandwich `W⁻¹ Q W⁻¹`, y tamaños mayores para evaluar si la
distribución escalada se estabiliza. También se necesita verificar el
óptimo interior del criterio ideal y el diagnóstico conjunto con una
referencia calibrada. El análisis completo de los supuestos está en
`carma21_asymptotic_normality_review.md`.

## Reproducción y archivos

Desde la raíz de v2:

```powershell
.\venv\Scripts\python.exe .\simulations_experiment_carma21.py --sizes 1000 5000 --reps 500 --workers 8 --periodogram-backend finufft --coprime-margin 0.02 --output results/carma21_v2_coprime_1000_5000.csv
.\venv\Scripts\python.exe .\asymptotic_normality_diagnostics.py --constrained
```

El CSV de estimaciones es `carma21_v2_coprime_1000_5000.csv`; su resumen
es `carma21_v2_coprime_1000_5000_summary.csv` y el diseño queda en
`carma21_v2_coprime_1000_5000.csv.design.json`. Los diagnósticos y las
gráficas son `carma21_coprime_normality_diagnostics.csv`,
`carma21_coprime_normality_qq.png` y
`carma21_coprime_normality_joint_qq.png`. El script reanuda el CSV sin
repetir las réplicas completadas cuando se usa el mismo diseño.
