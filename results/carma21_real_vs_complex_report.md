# CARMA(2,1): raíces reales y complejas conjugadas

## Diseños

Se comparan dos procesos generadores CARMA(2,1). Ambos usan
`a1=0.8`, `b0=0.08`, los mismos dos conductores de Lévy centrados,
observaciones renewal exponenciales de tasa 1 y la misma configuración de
simulación y estimación. Solo cambia el coeficiente verdadero `a2`.

| Caso | `a(z)` | Raíces verdaderas de `a` | Discriminante `a1²-4a2` | `a(-b0)` verdadero |
|---|---|---|---:|---:|
| Reales, ya existente | `z²+0.8z+0.15` | `-0.3`, `-0.5` | 0.04 | 0.0924 |
| Complejas, nuevo | `z²+0.8z+0.32` | `-0.4±0.4i` | -0.64 | 0.2624 |

Las raíces tienen parte real negativa y ninguna cancela la raíz de
`b(z)=z+0.08`. Se usa el mismo rectángulo de búsqueda, intersectado con
`a2-a1*b0+b0²>=0.02`, y la misma malla adaptativa en `[-20,20]` con
periodograma `finufft`. Para cada caso hay 500 réplicas por conductor y
`n=100,500,1000,5000`. Las semillas y los tiempos coinciden por réplica, pero el
burn-in depende de las raíces; por eso los incrementos del conductor que
llegan a cada observación no forman una comparación pareada.

## Recuperación de parámetros

Cada celda muestra media (RMSE) sobre 500 réplicas. Las verdades comunes
son `a1=0.8`, `b0=0.08` y varianza de Lévy 2 para Poisson compuesto o 0.5
para Variance Gamma. La verdad de `a2` es 0.15 o 0.32 según el caso.

| Raíces | Conductor | n | `a1` | `a2` | `b0` | Varianza de Lévy |
|---|---|---:|---:|---:|---:|---:|
| Reales | Poisson compuesto | 100 | 0.774 (0.441) | 0.268 (0.217) | 0.183 (0.222) | 1.689 (1.235) |
| Reales | Poisson compuesto | 500 | 0.783 (0.207) | 0.201 (0.132) | 0.130 (0.157) | 1.836 (0.620) |
| Reales | Poisson compuesto | 1000 | 0.791 (0.142) | 0.180 (0.099) | 0.110 (0.114) | 1.908 (0.450) |
| Reales | Poisson compuesto | 5000 | 0.800 (0.067) | 0.153 (0.035) | 0.082 (0.040) | 1.994 (0.213) |
| Reales | Variance Gamma | 100 | 0.794 (0.437) | 0.259 (0.207) | 0.181 (0.222) | 0.426 (0.297) |
| Reales | Variance Gamma | 500 | 0.781 (0.217) | 0.202 (0.137) | 0.130 (0.156) | 0.467 (0.180) |
| Reales | Variance Gamma | 1000 | 0.799 (0.150) | 0.183 (0.101) | 0.113 (0.121) | 0.483 (0.122) |
| Reales | Variance Gamma | 5000 | 0.799 (0.064) | 0.158 (0.038) | 0.086 (0.043) | 0.497 (0.053) |
| Complejas | Poisson compuesto | 100 | 0.794 (0.440) | 0.365 (0.171) | 0.142 (0.185) | 1.834 (1.367) |
| Complejas | Poisson compuesto | 500 | 0.783 (0.198) | 0.352 (0.115) | 0.113 (0.133) | 1.899 (0.602) |
| Complejas | Poisson compuesto | 1000 | 0.788 (0.142) | 0.342 (0.086) | 0.102 (0.106) | 1.926 (0.433) |
| Complejas | Poisson compuesto | 5000 | 0.792 (0.065) | 0.327 (0.036) | 0.078 (0.054) | 1.986 (0.205) |
| Complejas | Variance Gamma | 100 | 0.757 (0.400) | 0.363 (0.159) | 0.135 (0.186) | 0.445 (0.309) |
| Complejas | Variance Gamma | 500 | 0.786 (0.197) | 0.353 (0.118) | 0.110 (0.135) | 0.470 (0.160) |
| Complejas | Variance Gamma | 1000 | 0.779 (0.135) | 0.352 (0.096) | 0.112 (0.119) | 0.473 (0.114) |
| Complejas | Variance Gamma | 5000 | 0.801 (0.062) | 0.327 (0.039) | 0.078 (0.058) | 0.502 (0.053) |

Las RMSE de `a1` y `a2` disminuyen al crecer `n` en ambos diseños. Con
`n=100`, terminan cerca de algún límite rectangular 347/500 y 350/500
ajustes del caso real, y 368/500 y 381/500 del complejo (Poisson compuesto
y Variance Gamma, respectivamente). Con `n=500`, las cuentas bajan a
196/500, 179/500, 238/500 y 258/500. El margen curvo de coprimalidad
se respeta también en estos tamaños pequeños; 87 de las 2.000 nuevas
estimaciones reales y 15 de las 2.000 complejas terminaron prácticamente
sobre él (tolerancia `1e-6`).

La estimación de `b0` es más difícil en el caso complejo: con
`n=5000`, 117/500 ajustes de Poisson compuesto y 131/500 de Variance
Gamma terminan cerca del límite inferior `b0=0.01`, frente a 8/500 y
11/500 en el caso real. Para `n=1000`, las cuentas de límite rectangular
en el caso complejo son 191/500 y 200/500. Este comportamiento debe
considerarse al estudiar la
distribución finita de `b0` o la normalidad asintótica.

## Raíces de los ajustes y normalidad

La etiqueta «reales» o «complejas» corresponde a las **raíces verdaderas**
del proceso generador. El optimizador no restringe el signo del
discriminante de las estimaciones. En el caso real, cuyo discriminante
verdadero es solo 0.04, 276/500 estimaciones tienen raíces complejas a
`n=1000` para cada conductor; a `n=5000` son 212/500 en Poisson compuesto
y 238/500 en Variance Gamma. En el caso complejo, 484/500 y 488/500
estimaciones tienen raíces complejas a `n=1000`, y las 500 de cada
conductor las tienen a `n=5000`. A `n=100` y `n=500`, ambos diseños
muestran más cruces del discriminante; los CSV de ajustes permiten
inspeccionar estos tamaños por separado.

El diagnóstico de `sqrt(n)*(theta_hat-theta_0)` para el caso complejo se
genera con `asymptotic_normality_diagnostics.py --complex`. Su CSV incluye
los cuatro tamaños; las gráficas Q-Q comparan `n=1000,5000`. A `n=5000`,
las pruebas marginales de normalidad siguen rechazando para `a2` y `b0`
en ambos conductores (todas `p<1e-5`). La Q-Q conjunta basada en
distancias de Mahalanobis tiene cuantil 99 % de 12.56 para Poisson
compuesto y 11.20 para Variance Gamma, frente a 11.34 de `chi²(3)`;
son diagnósticos exploratorios calculados con covarianzas empíricas. Los
ajustes en el límite de `b0` y las aproximaciones numéricas impiden
interpretar esto como una comprobación del teorema límite.

## Reproducción

Desde la raíz de v2, el caso real ya está guardado en
`carma21_v2_coprime_1000_5000.csv` para los tamaños grandes. Las nuevas
corridas de `n=100,500` se reproducen con:

```powershell
.\venv\Scripts\python.exe .\simulations_experiment_carma21.py --roots real --sizes 100 500 --reps 500 --workers 4 --periodogram-backend finufft --coprime-margin 0.02 --output results/carma21_real_coprime_100_500.csv
.\venv\Scripts\python.exe .\simulations_experiment_carma21.py --roots complex --sizes 100 500 --reps 500 --workers 4 --periodogram-backend finufft --coprime-margin 0.02 --output results/carma21_complex_coprime_100_500.csv
```

El caso complejo de tamaños grandes se reproduce con:

```powershell
.\venv\Scripts\python.exe .\simulations_experiment_carma21.py --roots complex --sizes 1000 5000 --reps 500 --workers 8 --periodogram-backend finufft --coprime-margin 0.02 --output results/carma21_complex_coprime_1000_5000.csv
.\venv\Scripts\python.exe .\asymptotic_normality_diagnostics.py --constrained
.\venv\Scripts\python.exe .\asymptotic_normality_diagnostics.py --complex
```

Cada CSV de ajustes tiene un `_summary.csv` y un `.csv.design.json` para
registrar el diseño y permitir reanudar sin mezclar configuraciones.
Los archivos del caso complejo de tamaños grandes son
`carma21_complex_coprime_1000_5000.csv` (cada ajuste),
`carma21_complex_coprime_1000_5000_summary.csv` (medias y RMSE) y
`carma21_complex_coprime_1000_5000.csv.design.json` (diseño para reanudar).
El diagnóstico produce `carma21_complex_normality_diagnostics.csv` y las
figuras `carma21_complex_normality_qq.png` y
`carma21_complex_normality_joint_qq.png`. El experimento real y sus
limitaciones están detallados en `carma21_coprime_1000_5000_report.md`.
