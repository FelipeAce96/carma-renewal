# CARMA(2,1) con 5000 observaciones

## Diseño

Se prolongó el experimento de `carma21_v2_500_adaptive_report.md` a
`n=5000`, conservando los parámetros `a(z)=z²+0.8z+0.15` y
`b(z)=z+0.08`, los dos conductores centrados, la tasa de observación 1,
el paso máximo de Euler 0.01, el intervalo de frecuencias `[-20,20]`,
los límites de optimización y la semilla base `20261209`. Se hicieron
500 réplicas independientes por conductor.

La malla adaptativa utilizó entre 121395 y 132353 nodos con Poisson
compuesto y entre 121763 y 132947 con Variance Gamma. Para calcular el
periodograma se empleó FINUFFT con precisión solicitada `1e-12` y un hilo
por proceso. En un piloto pareado, las estimaciones de ambos conductores
difirieron de las obtenidas por la suma directa en menos de `2e-9`. La
actualización de Euler para los dos estados y la forma espectral cerrada
del CARMA(2,1) se comprobaron contra las implementaciones matriciales
generales.

Comando de reproducción:

```powershell
.\venv\Scripts\python.exe .\simulations_experiment_carma21.py --sizes 5000 --reps 500 --workers 8 --periodogram-backend finufft --output results/carma21_v2_n5000_adaptive.csv
```

## Resultados

Cada celda es **media (RMSE)** en 500 réplicas. Los valores verdaderos
son `a1=0.8`, `a2=0.15`, `b0=0.08`; la varianza verdadera de `L(1)`
es 2 para Poisson compuesto y 0.5 para Variance Gamma.

| Conductor | n | a1 | a2 | b0 | Var[L(1)] | Éxito numérico | En límite |
|---|---:|---:|---:|---:|---:|---:|---:|
| Poisson compuesto | 5000 | 0.800 (0.067) | 0.153 (0.035) | 0.082 (0.040) | 1.994 (0.213) | 483/500 | 8/500 |
| Variance Gamma | 5000 | 0.799 (0.064) | 0.158 (0.038) | 0.086 (0.043) | 0.497 (0.053) | 487/500 | 11/500 |

Las 1000 filas de `carma21_v2_n5000_adaptive.csv` tienen claves únicas
`(conductor,n,réplica)` y están resumidas en
`carma21_v2_n5000_adaptive_summary.csv`. Las medias y RMSE incluyen
todos los ajustes finitos. `En límite` indica que al menos un parámetro
dinámico está a no más de 0.1 % del ancho de su intervalo respecto de un
extremo; `éxito numérico` es la señal del optimizador, no un criterio de
calidad estadística.

## Comparación con 1000 observaciones

La malla adaptativa y el mismo modelo se usaron en ambos tamaños. Las
RMSE bajan en los cuatro parámetros:

| Conductor | n | RMSE a1 | RMSE a2 | RMSE b0 | RMSE Var[L(1)] | En límite |
|---|---:|---:|---:|---:|---:|---:|---:|
| Poisson compuesto | 1000 | 0.142 | 0.098 | 0.112 | 0.447 | 108/500 |
| Poisson compuesto | 5000 | 0.067 | 0.035 | 0.040 | 0.213 | 8/500 |
| Variance Gamma | 1000 | 0.152 | 0.103 | 0.123 | 0.122 | 115/500 |
| Variance Gamma | 5000 | 0.064 | 0.038 | 0.043 | 0.053 | 11/500 |

Las medias con `n=5000` quedan próximas a los cuatro valores verdaderos.
La correlación entre las estimaciones de `a2` y `b0` sigue siendo alta
(0.889 y 0.898), pero su dispersión se redujo y sus medianas también se
acercan a la verdad. El resultado aporta evidencia empírica de mejor
recuperación al aumentar `n` en este diseño; no constituye una prueba
de consistencia asintótica.
