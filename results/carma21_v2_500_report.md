# Experimento CARMA(2,1): malla fija, 500 réplicas por escenario

Esta es la corrida exploratoria con 4097 nodos en todos los tamaños. Una
comprobación pareada posterior mostró sensibilidad de `a2` y `b0` a la
resolución de frecuencia, por lo que el experimento principal usa una malla
adaptativa y se guarda en archivos separados.

## Diseño

- Modelo: `a(z) = z² + 0.8z + 0.15 = (z+0.3)(z+0.5)` y `b(z) = z+0.08`.
  Las raíces AR `-0.3` y `-0.5` son estables y la raíz MA `-0.08` no las
  cancela.
- Conductores centrados: Poisson compuesto con intensidad 2 y saltos
  `N(0,1)`, o Variance Gamma simétrico, diferencia de dos procesos Gamma
  independientes con forma `t` y tasa 2. Sus varianzas verdaderas por unidad
  de tiempo son 2 y 0.5, respectivamente.
- Observaciones: `n = 100, 500, 1000`, gaps exponenciales independientes de
  tasa 1; 500 réplicas por combinación, 3000 ajustes en total.
- Simulación de estado por Euler con paso máximo 0.01 y burn-in interno del
  simulador. Estimación Whittle de renovación exponencial con frecuencias
  entre -20 y 20, 4097 nodos, serie sin centrar y límites
  `a1 ∈ [0.2, 2]`, `a2 ∈ [0.02, 0.6]`, `b0 ∈ [0.01, 0.5]`.
- Semilla base `20261209`; cada réplica fija semillas independientes para
  observaciones, conductor y optimizador.

Comando: `python simulations_experiment_carma21.py --workers 4`.

## Resultados

Cada celda de parámetro muestra **media (RMSE)** en 500 réplicas. Los
verdaderos valores son `a1=0.8`, `a2=0.15`, `b0=0.08` y la varianza indicada
en la primera columna.

| Conductor | n | a1 | a2 | b0 | Var[L(1)] | Éxito numérico | En límite |
|---|---:|---:|---:|---:|---:|---:|---:|
| Poisson compuesto, σ²=2 | 100 | 0.793 (0.473) | 0.254 (0.205) | 0.171 (0.210) | 1.752 (1.301) | 496/500 | 333/500 |
| Poisson compuesto, σ²=2 | 500 | 0.783 (0.209) | 0.198 (0.129) | 0.126 (0.153) | 1.844 (0.629) | 491/500 | 195/500 |
| Poisson compuesto, σ²=2 | 1000 | 0.788 (0.192) | 0.200 (0.133) | 0.127 (0.150) | 1.858 (0.558) | 492/500 | 183/500 |
| Variance Gamma, σ²=0.5 | 100 | 0.821 (0.473) | 0.243 (0.192) | 0.167 (0.208) | 0.447 (0.315) | 492/500 | 333/500 |
| Variance Gamma, σ²=0.5 | 500 | 0.786 (0.231) | 0.202 (0.138) | 0.130 (0.156) | 0.469 (0.180) | 497/500 | 179/500 |
| Variance Gamma, σ²=0.5 | 1000 | 0.795 (0.200) | 0.203 (0.139) | 0.131 (0.155) | 0.470 (0.141) | 497/500 | 183/500 |

Los 3000 registros tienen claves `(conductor, n, réplica)` únicas. El resumen
incluye todos los ajustes finitos, también cuando el optimizador informa
`success=False` o alcanza un límite. `En límite` significa que alguno de los
tres coeficientes dinámicos quedó a una distancia no mayor que 0.1 % del
ancho de su intervalo de búsqueda respecto de un extremo.

## Lectura de los resultados

La RMSE de `a1` y de la varianza baja claramente de `n=100` a `n=1000`.
Para `a2` y `b0`, la mejora de `n=500` a `n=1000` es escasa y sus medias
siguen por encima de la verdad. Las medianas con `n=1000` son más cercanas:
`a2=0.161`, `b0=0.075` en Poisson compuesto y `a2=0.165`, `b0=0.077` en
Variance Gamma. Esto muestra una distribución asimétrica, con estimaciones
altas que elevan la media. En `n=1000`, la correlación muestral entre `a2`
y `b0` estimados es 0.893 y 0.908, respectivamente. Ambos coeficientes
comparten una dirección de ajuste débilmente identificada en este diseño.

El gran número de ajustes en límites, especialmente de `b0` cerca de su
límite inferior, impide interpretar el `success` del optimizador como prueba
de buena recuperación de todos los parámetros. Estos resultados muestran
estabilidad y recuperación parcial, pero **no** evidencia suficiente de
convergencia de `a2` y `b0` en el rango de tamaños considerado.

La malla fija reproduce la elección del experimento OU anterior. Para
`n=1000`, su paso de frecuencia puede ser grande respecto al horizonte de
observación, por lo que una comparación con una malla más fina sería útil
antes de atribuir el sesgo únicamente a identificabilidad estadística.

Datos: `carma21_v2_500.csv`; resumen calculado: `carma21_v2_500_summary.csv`.
