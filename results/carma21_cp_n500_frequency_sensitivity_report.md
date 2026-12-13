# Sensibilidad a `U` y `m`: CARMA(2,1), Poisson compuesto, `n=500`

## Diseño

Se reutilizó el diseño de raíces reales: `a(z)=z²+0.8z+0.15`,
`b(z)=z+0.08`, varianza de Lévy verdadera 2, tiempos renewal exponenciales
de tasa 1 y margen de coprimalidad 0.02. Se simularon las mismas 500
trayectorias y se ajustó cada una en las doce combinaciones de
`U={10,20,50,100}` y `m={4097,16385,65537}`. Los nodos son
`linspace(-U,U,m)`, de modo que `Δu=2U/(m-1)`. Se conservan FINUFFT, los
límites de optimización, las semillas y el paso de Euler 0.01. Cada
combinación usa la misma semilla del optimizador en cada réplica.

El experimento original con `n=500` y `U=20` usaba una malla adaptativa de
11.039–14.591 nodos. La nueva malla fija `m=16385` da estimaciones casi
idénticas: la diferencia cuadrática media pareada respecto a la corrida
original es menor que `6e-7` en cada uno de los cuatro parámetros.

## Resultados

Cada celda muestra media (RMSE) sobre 500 réplicas. La columna «gruesa»
cuenta las réplicas con `Δu × T > π`, donde `T` es el horizonte observado.
Es una alerta de resolución, no una condición necesaria de error.

| U | m | Gruesa / 500 | `a1`, verdad 0.8 | `a2`, verdad 0.15 | `b0`, verdad 0.08 | Varianza, verdad 2 |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 4097 | 0 | 0.783 (0.208) | 0.200 (0.131) | 0.128 (0.156) | 1.838 (0.629) |
| 10 | 16385 | 0 | 0.783 (0.208) | 0.200 (0.131) | 0.128 (0.156) | 1.838 (0.629) |
| 10 | 65537 | 0 | 0.783 (0.208) | 0.200 (0.131) | 0.128 (0.156) | 1.838 (0.629) |
| 20 | 4097 | 500 | 0.783 (0.207) | 0.201 (0.132) | 0.130 (0.157) | 1.836 (0.620) |
| 20 | 16385 | 0 | 0.783 (0.207) | 0.201 (0.132) | 0.130 (0.157) | 1.836 (0.620) |
| 20 | 65537 | 0 | 0.783 (0.207) | 0.201 (0.132) | 0.130 (0.157) | 1.836 (0.620) |
| 50 | 4097 | 500 | 0.772 (0.293) | 0.224 (0.168) | 0.152 (0.188) | 1.768 (0.770) |
| 50 | 16385 | 106 | 0.783 (0.207) | 0.200 (0.131) | 0.128 (0.156) | 1.839 (0.618) |
| 50 | 65537 | 0 | 0.783 (0.207) | 0.200 (0.131) | 0.128 (0.156) | 1.839 (0.618) |
| 100 | 4097 | 500 | 0.729 (0.387) | 0.246 (0.192) | 0.167 (0.210) | 1.605 (0.986) |
| 100 | 16385 | 500 | 0.784 (0.207) | 0.199 (0.130) | 0.127 (0.156) | 1.841 (0.620) |
| 100 | 65537 | 0 | 0.783 (0.207) | 0.201 (0.131) | 0.129 (0.156) | 1.838 (0.616) |

Los 6.000 ajustes terminaron con `success=True` y respetaron el margen
de coprimalidad dentro de la tolerancia numérica. El número de ajustes
próximos a un límite rectangular pasó de 196/500 con `U=20,m=65537` a
271/500 con `U=50,m=4097` y 334/500 con `U=100,m=4097`.

![RMSE de los cuatro parámetros frente a U para cada m](carma21_cp_n500_frequency_sensitivity_rmse.png)

## Comparación pareada de mallas

Para aislar el efecto de `m`, se calculó en cada réplica la diferencia entre
su ajuste y el de `m=65537` **con el mismo `U`**. La tabla muestra la raíz
de la media de esas diferencias al cuadrado, por parámetro:

| U | m frente a 65537 | `a1` | `a2` | `b0` | Varianza |
|---:|---:|---:|---:|---:|---:|
| 10 | 4097 | 0.000003 | 0.000001 | 0.000002 | 0.000014 |
| 20 | 4097 | 0.000012 | 0.000012 | 0.000009 | 0.000043 |
| 50 | 4097 | 0.236 | 0.135 | 0.153 | 0.606 |
| 50 | 16385 | <0.000001 | <0.000001 | <0.000001 | <0.000001 |
| 100 | 4097 | 0.372 | 0.187 | 0.208 | 0.939 |
| 100 | 16385 | 0.029 | 0.033 | 0.037 | 0.099 |

Para `U=50,m=4097`, al menos un coeficiente dinámico cambia más de 0.05
en 463/500 réplicas respecto a `m=65537`; para `U=100,m=4097` ocurre
en 480/500. Con `U=100,m=16385`, ocurre en 39/500. Las medias de
`U=100,m=16385` parecen estables a tres decimales, pero la comparación
pareada revela diferencias en algunas trayectorias. La alerta
`Δu × T > π` es conservadora: marca todas las réplicas de
`U=20,m=4097` y 106 de `U=50,m=16385`, aunque sus ajustes casi coinciden
con la malla más fina.

Con `m=65537`, cambiar `U` de 20 a 10, 50 o 100 produce diferencias
cuadráticas medias pareadas de `a1` iguales a 0.0061, 0.0027 y 0.0020;
para `a2`, 0.0202, 0.0175 y 0.0129; para `b0`, 0.0233, 0.0192 y
0.0142. Son menores que las RMSE Monte Carlo respectivas (~0.207,
0.131 y 0.156). En este escenario, ampliar `[-20,20]` hasta
`[-100,100]` no cambia materialmente la recuperación **cuando `m` crece
lo suficiente**. Esto no sustituye el control de la truncación para otros
tamaños, conductores o parámetros.

## Reproducción

```powershell
.\venv\Scripts\python.exe .\frequency_sensitivity_carma21.py --reps 500 --workers 8
```

El script guarda cada ajuste en
`carma21_cp_n500_frequency_sensitivity.csv`, su diseño en
`carma21_cp_n500_frequency_sensitivity.csv.design.json`, el resumen en
`carma21_cp_n500_frequency_sensitivity_summary.csv` y la figura en
`carma21_cp_n500_frequency_sensitivity_rmse.png`. Repetir el comando
recalcula el resumen y la figura sin repetir los ajustes completados.
