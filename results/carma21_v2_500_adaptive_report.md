# Recuperación de parámetros CARMA(2,1) con malla adaptativa

## Diseño y reproducción

El modelo es `a(z)=z²+0.8z+0.15=(z+0.3)(z+0.5)` y `b(z)=z+0.08`.
Sus raíces AR `-0.3` y `-0.5` son estables y la raíz MA `-0.08` no las
cancela. Se usaron dos conductores de media cero: Poisson compuesto con
intensidad 2 y saltos `N(0,1)`, y Variance Gamma simétrico como diferencia
de dos procesos Gamma con forma `t` y tasa 2. Las varianzas verdaderas de
`L(1)` son 2 y 0.5, respectivamente.

Para cada conductor y `n ∈ {100,500,1000}` se generaron 500 trayectorias
independientes con gaps exponenciales de tasa 1. La simulación usa Euler con
paso máximo 0.01 y el burn-in del simulador v2. El ajuste usa el criterio de
Whittle para renovación exponencial, `center=False`, frecuencias en
`[-20,20]`, límites `a1 ∈ [0.2,2]`, `a2 ∈ [0.02,0.6]`,
`b0 ∈ [0.01,0.5]`, evolución diferencial con máximo 100 iteraciones y
refinamiento L-BFGS-B. Cada ajuste fija semillas para tiempos, conductor y
optimizador a partir de la semilla base `20261209`.

El número de nodos es `max(4097, 2*ceil(2*20*T/pi)+1)`, donde
`T=times[-1]-times[0]`. Así, el paso de frecuencia multiplicado por el
horizonte es a lo sumo `pi/2` cuando la malla crece. Para `n=100` se usaron
4097 nodos; para `n=500`, entre 11039 y 14657; para `n=1000`, entre 23163
y 28419.

Desde la raíz de v2:

```powershell
.\venv\Scripts\python.exe .\simulations_experiment_carma21.py --workers 4
```

## Resultados

Cada celda de parámetro es **media (RMSE)** de 500 estimaciones. Los
valores verdaderos son `a1=0.8`, `a2=0.15`, `b0=0.08` y la varianza
indicada en la primera columna. El RMSE es
`sqrt(mean((estimación − verdad)²))`.

| Conductor | n | a1 | a2 | b0 | Var[L(1)] | Éxito numérico | En límite |
|---|---:|---:|---:|---:|---:|---:|---:|
| Poisson compuesto, σ²=2 | 100 | 0.793 (0.473) | 0.254 (0.205) | 0.171 (0.210) | 1.752 (1.301) | 496/500 | 333/500 |
| Poisson compuesto, σ²=2 | 500 | 0.783 (0.209) | 0.198 (0.129) | 0.126 (0.153) | 1.844 (0.629) | 485/500 | 195/500 |
| Poisson compuesto, σ²=2 | 1000 | 0.791 (0.142) | 0.180 (0.098) | 0.109 (0.112) | 1.910 (0.447) | 489/500 | 108/500 |
| Variance Gamma, σ²=0.5 | 100 | 0.821 (0.473) | 0.243 (0.192) | 0.167 (0.208) | 0.447 (0.315) | 492/500 | 333/500 |
| Variance Gamma, σ²=0.5 | 500 | 0.786 (0.231) | 0.202 (0.138) | 0.130 (0.156) | 0.469 (0.180) | 494/500 | 179/500 |
| Variance Gamma, σ²=0.5 | 1000 | 0.800 (0.152) | 0.184 (0.103) | 0.115 (0.123) | 0.483 (0.122) | 493/500 | 115/500 |

El archivo `carma21_v2_500_adaptive.csv` contiene las 3000 réplicas, con
identificadores `(conductor,n,réplica)` únicos. El archivo
`carma21_v2_500_adaptive_summary.csv` contiene las cifras de esta tabla y
el rango de nodos por escenario. Todas las medias y RMSE incluyen los
ajustes finitos, también cuando el optimizador no informa éxito o algún
coeficiente queda cerca de un límite. `En límite` significa distancia no
mayor que 0.1 % del ancho del intervalo a cualquiera de sus extremos.

## Efecto de la resolución y lectura estadística

Se hizo también una corrida con **las mismas trayectorias y semillas**,
pero con 4097 nodos fijos, guardada en `carma21_v2_500.csv`. En `n=100`
los resultados son idénticos. En `n=500` las medias y RMSE de los cuatro
parámetros coinciden a tres decimales. En `n=1000`, la malla adaptativa
reduce el RMSE de todos los parámetros:

| Conductor | Malla | RMSE a1 | RMSE a2 | RMSE b0 | RMSE Var[L(1)] | En límite |
|---|---|---:|---:|---:|---:|---:|
| Poisson compuesto | Fija | 0.192 | 0.133 | 0.150 | 0.558 | 183/500 |
| Poisson compuesto | Adaptativa | 0.142 | 0.098 | 0.112 | 0.447 | 108/500 |
| Variance Gamma | Fija | 0.200 | 0.139 | 0.155 | 0.141 | 183/500 |
| Variance Gamma | Adaptativa | 0.152 | 0.103 | 0.123 | 0.122 | 115/500 |

Así, la malla fija ocultaba parte de la mejora al aumentar `n`. Con la
malla adaptativa, la RMSE decrece en los cuatro parámetros entre 100, 500
y 1000 observaciones para ambos conductores. Esto es evidencia de mejor
recuperación en **este rango de tamaños**, no una demostración de
consistencia asintótica.

`a2` y `b0` siguen siendo los más difíciles de separar: con `n=1000`,
la correlación entre sus estimaciones es 0.912 en Poisson compuesto y
0.911 en Variance Gamma. Sus medianas (`a2=0.158`, `b0=0.083` y
`a2=0.159`, `b0=0.079`) están cerca de la verdad, pero las medias se
desplazan hacia arriba por estimaciones altas. Todavía hay 108 y 115 de
500 ajustes en algún límite. El éxito numérico del optimizador no equivale
a recuperación estadística precisa. La Tabla 5.3 original corresponde a
CARMA(1,0), por lo que aquí la comparación con ella es de diseño y método,
sin cifras CARMA(2,1) publicadas contra las cuales contrastar esta tabla.
