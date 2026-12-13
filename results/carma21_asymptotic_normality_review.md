# Normalidad asintótica: revisión del paper y diagnóstico de v2

## Alcance exacto del resultado

En el paper de Bosserhoff, Francisci y Stelzer, el **Teorema 1(i)** afirma,
para un número fijo `n` de observaciones que crece, que

```text
sqrt(n) * (theta_hat_n - theta_0)  =>  N(0, Sigma_0),
Sigma_0 = W^(-1) Q W^(-1),
theta = (a1, ..., ap, b0, ..., b(q-1)).
```

El Teorema 1(ii) usa el conteo aleatorio `N(T)` al crecer el horizonte `T`;
nuestro experimento fija `n` y, por tanto, corresponde al caso (i). `W` es
la Hessiana poblacional de `K` (ecuación 31) y `Q` es la covarianza límite
del gradiente del criterio (ecuaciones 32 y 74). La normalidad procede del
Lema 5 sobre el **periodograma integrado**, no de una afirmación de que
cada ordenada del periodograma sea normal.

El paper solo demuestra **consistencia** para el estimador de la varianza
`sigma2_l1` del conductor (después del Teorema 1); no establece en ese
resultado una CLT conjunta para `(theta_hat, sigma2_hat)`. Por eso los
diagnósticos de normalidad de este archivo se restringen a
`theta=(a1,a2,b0)`.

El Teorema 1 requiere: (H1) conductor centrado con varianza positiva y
momento finito de orden `4+delta`; (H2) gaps iid independientes del
conductor, con las condiciones indicadas para su densidad y momentos;
(H3) espacio de parámetros compacto, estable y sin raíces comunes entre
`a` y `b` para **todos** sus puntos, con la verdad en el interior;
(H4) identificabilidad de la forma espectral normalizada; y `W`
invertible.

## Correspondencia con nuestras simulaciones

Los conductores usados (Poisson compuesto con saltos normales y Variance
Gamma simétrico) son centrados y tienen todos los momentos. Los gaps
exponenciales de tasa 1 son iid e independientes del ruido. El paper
trata explícitamente el muestreo exponencial y señala que satisface su
condición de anti-aliasing bajo los demás supuestos. La verdad
`(a1,a2,b0)=(0.8,0.15,0.08)` está en el interior de los límites usados.

Para CARMA(2,1), `a1>0` y `a2>0` garantizan estabilidad, y los límites
de la corrida original lo aseguran. **La parte de (H3) sobre raíces comunes
fallaba para el rectángulo completo de optimización original.** Por ejemplo, los dos puntos
admisibles

```text
(a1,a2,b0) = (0.8, 0.15, 0.3)  y  (0.9, 0.2, 0.4)
```

tienen, respectivamente, `a(z)=(z+0.3)(z+0.5)`, `b(z)=z+0.3` y
`a(z)=(z+0.4)(z+0.5)`, `b(z)=z+0.4`. Ambos se reducen al mismo OU y
producen el mismo espectro. Así, la identificabilidad global (H4) tampoco
se cumple literalmente para ese rectángulo. La verdad no está en la
superficie de cancelación: `a(-b0)=b0²-a1*b0+a2=0.0924`. Con `n=5000`,
ninguna estimación quedó a menos de 0.01 de esa superficie; este problema
formal no explica por sí solo la asimetría observada.

Una cuadratura numérica de la fórmula (31) sobre toda la recta, con
`sigma2_l1=1`, da autovalores de `-W` iguales a
`(0.107846, 0.250250, 3.761920)`. La matriz en la verdad parece
invertible, con número de condición aproximado de 34.9. La función que
reproduce este cálculo está en `asymptotic_normality_diagnostics.py`.

## Diagnóstico preliminar con los CSV guardados

Se usaron las 500 réplicas de cada conductor para `n=100,500,1000,5000`.
El objeto del teorema es `Z_n=sqrt(n)*(theta_hat-theta_0)`. Para
`n=5000`, los resultados marginales son:

| Conductor | Parámetro | Media de Z_n | DE de Z_n | Asimetría | p de prueba de normalidad |
|---|---|---:|---:|---:|---:|
| Poisson compuesto | a1 | -0.01 | 4.74 | 0.16 | 0.0954 |
| Poisson compuesto | a2 | 0.24 | 2.45 | 0.85 | 3.56e-14 |
| Poisson compuesto | b0 | 0.16 | 2.84 | 0.92 | 2.03e-16 |
| Variance Gamma | a1 | -0.08 | 4.53 | 0.26 | 0.0606 |
| Variance Gamma | a2 | 0.58 | 2.64 | 1.05 | 1.94e-22 |
| Variance Gamma | b0 | 0.42 | 3.03 | 1.31 | 3.72e-32 |

La prueba es `scipy.stats.normaltest`, que combina asimetría y curtosis.
Las p pequeñas son una descripción de la distribución **a este n**; no
refutan un teorema sobre el límite cuando `n→∞`. Las Q-Q marginales
(`carma21_normality_qq.png`) muestran que `a1` se acerca a la recta
normal, mientras que `a2` y `b0` conservan una cola derecha marcada.
El patrón persiste si se consideran solo ajustes exitosos y lejos de
los límites. No superar una prueba de normalidad para `a1` tampoco
demuestra que esa coordenada sea normal.

El teorema es **conjunto** en tres dimensiones. Como diagnóstico adicional,
la Q-Q de distancias de Mahalanobis frente a `chi-cuadrado(3)`
(`carma21_normality_joint_qq.png`) todavía muestra colas más pesadas
con `n=5000`. Su cuantil 99 % es 14.61 en Poisson compuesto y 15.49 en
Variance Gamma, frente a 11.34 de la referencia chi-cuadrado. Estas
distancias usan la media y covarianza empíricas, así que son un diagnóstico
exploratorio, no una prueba formal calibrada.

Entre `n=1000` y `n=5000`, la asimetría de `a2` y `b0` disminuye y
los ajustes en límites bajan de 108 a 8 en Poisson compuesto y de 115 a
11 en Variance Gamma. Aun así, la desviación estándar de `Z_n` para
`a2` y `b0` también cambia apreciablemente: en Poisson compuesto pasa
de `(2.96,3.44)` a `(2.45,2.84)` y en Variance Gamma de `(3.06,3.73)`
a `(2.64,3.03)`. La covarianza escalada todavía no parece estabilizada.

## Qué falta para una comprobación cercana al Teorema 1

1. **Espacio de parámetros admisible: corregido.** Se intersectó el
   rectángulo original con `a(-b0)>=0.02`; la verdad sigue en el interior.
   Se repitieron 500 ajustes por conductor para `n=100,500,1000,5000`,
   con raíces verdaderas reales y complejas conjugadas. Véanse
   `carma21_coprime_1000_5000_report.md` y
   `carma21_real_vs_complex_report.md`. Esta corrección elimina
   el contraejemplo de cancelación de la corrida original.
2. **Control de la aproximación numérica.** El teorema usa un CARMA
   estacionario continuo y una integral en toda la recta. Nuestro
   simulador parte de cero con un burn-in finito y usa Euler con paso
   fijo 0.01; el criterio trunca la
   integral a `[-20,20]`. Antes de atribuir las colas a falta de tamaño
   muestral, se necesitan estudios pareados con pasos de Euler menores,
   límites de frecuencia mayores y mallas más finas. La precisión debe
   evaluarse en la escala `sqrt(n)`; el paper no proporciona una garantía
   automática para nuestra combinación de aproximaciones.
3. **Covarianza teórica o estimada de forma independiente.** v2 no
   calcula el gradiente espectral, `W`, `Q` ni la matriz sandwich
   `W^(-1) Q W^(-1)`. `Q` contiene dependencia de cuarto orden, relevante
   para ambos conductores no gaussianos; la inversa de la Hessiana sola
   no es el error estándar del teorema. Para contrastar covarianzas o
   construir intervalos se necesita implementar (31) y (32)/(74), o un
   estimador consistente de `Q` con una validación independiente.
4. **Óptimo y diagnóstico conjunto.** El teorema se refiere a un máximo
   global interior. La corrida original usa evolución diferencial y
   L-BFGS-B (la restringida usa SLSQP para el refinamiento), pero solo guarda un indicador `success` y si tocó un
   límite. Faltan gradientes finales, Hessiana, comparaciones entre
   arranques y un diagnóstico conjunto calibrado de normalidad y
   cobertura de intervalos. Con `n=5000` hubo 17 y 13 indicadores de
   fracaso numérico; excluirlos no elimina la asimetría observada.
5. **Más tamaños de muestra.** El número de réplicas (500) determina
   la precisión de los histogramas, pero es `n` lo que debe crecer
   para estudiar el límite. Se necesitan tamaños mayores que 5000 y
   comprobar estabilización de `sqrt(n)` por coordenada y de su
   covarianza conjunta, después de controlar los puntos anteriores.

Los archivos `carma21_normality_diagnostics.csv`,
`carma21_normality_qq.png` y `carma21_normality_joint_qq.png` se
regeneran con `python asymptotic_normality_diagnostics.py`. Esta revisión
es una **evaluación empírica preliminar**, no una prueba o refutación de
la normalidad asintótica del estimador ideal definido en el paper.
