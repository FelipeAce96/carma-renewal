# CARMA renewal v2

Esta carpeta contiene una implementación experimental para **simular procesos
CARMA(p,q) impulsados por procesos de Lévy** y **estimar sus parámetros a partir
de observaciones en tiempos irregulares**. El mecanismo de muestreo previsto
son intervalos independientes con distribución exponencial. La estimación usa
el periodograma irregular y un criterio de Whittle ponderado.

Este README describe la **v2 tal como está implementada**. Los módulos de
`src/carma-renewal/` se importan directamente; por ahora no hay un paquete
instalable con `pip install -e .`.

## Contenido

| Archivo | Responsabilidad |
|---|---|
| `src/carma-renewal/carma.py` | Parámetros CARMA, espectro, autocovarianza y simulación del estado |
| `src/carma-renewal/levy_drivers.py` | Generación de incrementos de los procesos de Lévy |
| `src/carma-renewal/utils.py` | Tiempos renewal y funciones auxiliares para gráficas |
| `src/carma-renewal/periodogram.py` | Periodograma en tiempos irregulares, con centrado opcional |
| `src/carma-renewal/integration.py` | Regla trapezoidal con peso de Cauchy |
| `src/carma-renewal/estimation.py` | Ajustes OU y CARMA general mediante el criterio de Whittle |
| `src/carma-renewal/acf.py` | ACF muestral y ACF teórica en observaciones renewal |
| `simulations_experiment.py` | Reproducción Monte Carlo de la Tabla 5.3 |
| `simulations_experiment_carma21.py` | Experimento análogo con CARMA(2,1) y 500 réplicas por escenario |
| `tests/` | Pruebas de simulación, ACF y centrado |

## Preparación del entorno

La v2 se verificó con Python 3.13.1. Desde la carpeta `carma-renewal-v2`, en
PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m unittest discover -s tests -q
```

El archivo `requirements.txt` incluye NumPy, SciPy, Matplotlib, FINUFFT y sus
dependencias fijadas. Si ya existe `venv`, basta usar su intérprete. Los
ejemplos siguientes suponen que el directorio de trabajo es la raíz de v2.
Como `src/carma-renewal` contiene un guion en el nombre, hay que agregar esa
carpeta a `sys.path` antes de importar sus módulos, tal como hacen los tests y
`simulations_experiment.py`.

## Ejemplo mínimo: simular y ajustar un OU

Este fragmento se puede guardar en un archivo `.py` en la raíz de v2 y ejecutar
con el Python del entorno virtual:

```python
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd() / "src" / "carma-renewal"))

import levy_drivers
from carma import CarmaModel, CarmaParameters
from estimation import CarmaEstimator
from levy_drivers import BrownianMotionProcess
from utils import get_renewal_times

# CARMA(1,0): a(z) = z + theta y b(z) = 1.
parameters = CarmaParameters(a=np.array([1.0]), b_free=np.array([]))
driver = BrownianMotionProcess(mu=0.0, sigma2=1.0)
model = CarmaModel(parameters, driver)

times = get_renewal_times(n=300, beta=1.0, seed=2026)
levy_drivers.rng = np.random.default_rng(3026)  # semilla del ruido de Lévy
values = model.simulate(times=times, delta=0.01)

fit = CarmaEstimator(p=1, q=0).fit_ou_exponential(
    times, values, beta=1.0, frequency_limit=20.0,
    frequency_points=4097, center=False,
)
print("theta estimado:", fit.params.a[0])
print("Var[L(1)] estimada:", fit.sigma2_l1)
print("convergió:", fit.success, fit.message)
```

Con 300 datos las estimaciones pueden variar sensiblemente entre semillas. La
semilla de `get_renewal_times` controla los tiempos, mientras que
`levy_drivers.rng` controla los incrementos del conductor.

## Modelo y orden de los parámetros

La clase `CarmaParameters` recibe dos vectores NumPy unidimensionales:

```text
a = [a1, ..., ap]           a(z) = z^p + a1*z^(p-1) + ... + ap
b_free = [b0, ..., b(q-1)]  b(z) = b0 + ... + b(q-1)*z^(q-1) + z^q
```

El coeficiente de `z^q` en `b` se fija en uno; `q = len(b_free)` y
`p = len(a)`, con `0 <= q < p`. Para `q=0`, `b_free` es un vector vacío y
`b(z)=1`. Los coeficientes de `a` van de la potencia mayor a la menor,
mientras que `b_free` va de la menor a la mayor.

| Modelo | `a` | `b_free` | `b_vector` interno |
|---|---|---|---|
| CARMA(1,0) | `[theta]` | `[]` | `[1]` |
| CARMA(2,0) | `[a1, a2]` | `[]` | `[1, 0]` |
| CARMA(2,1) | `[a1, a2]` | `[b0]` | `[b0, 1]` |
| CARMA(3,1) | `[a1, a2, a3]` | `[b0]` | `[b0, 1, 0]` |

La representación de estado usada es:

```text
dX(t) = A X(t) dt + e_p dL(t)
Y(t)  = bᵀ X(t)
```

`A` es la matriz compañera. El modelo es estable si todas las raíces de
`a(z)` tienen parte real negativa. `CarmaModel` rechaza un modelo inestable;
durante el ajuste general, las propuestas inestables reciben una penalización.
Para OU, `theta > 0` es la velocidad de reversión y `1/theta` es su escala
temporal.

## Procesos de Lévy disponibles

`levy_drivers.py` implementa `get_increments(times)`, que devuelve los
incrementos y su suma acumulada. También expone `sigma2_l1 = Var[L(1)]`, la
varianza por unidad de tiempo utilizada por el espectro teórico.

| Clase | Parámetros | Media por unidad de tiempo | `Var[L(1)]` |
|---|---|---:|---:|
| `BrownianMotionProcess` | `mu`, `sigma2` | `mu` | `sigma2` |
| `PoissonProcess` | `_lambda` | `_lambda` | `_lambda` |
| `CompoundPoissonProcess` | `_lambda`, `mu`, `sigma2` de saltos normales | `_lambda*mu` | `_lambda*(sigma2+mu²)` |
| `GammaProcess` | `alpha` (shape por tiempo), `beta` (rate) | `alpha/beta` | `alpha/beta²` |
| `SymmetricVarianceGammaProcess` | `alpha`, `beta` de dos Gamma independientes | 0 | `2*alpha/beta²` |

La `beta` de los procesos Gamma es una **tasa de la distribución Gamma**; no
es la tasa `beta` usada para los tiempos de observación. `PoissonProcess` y
`GammaProcess` no están centrados; Browniano y Poisson compuesto pueden tener
media no nula según sus parámetros. El estimador espectral supone una serie
centrada. Para esas situaciones, use `center=True` en el ajuste o construya
un conductor de media cero. `center=True` resta la media muestral, pero no
elimina tendencias ni cambios estructurales.

El generador aleatorio de los conductores es **global al módulo**
`levy_drivers`. Dos simulaciones consecutivas consumen el mismo flujo de
números aleatorios. Para repetir una trayectoria, establezca
`levy_drivers.rng = np.random.default_rng(semilla)` antes de simular.

## Tiempos de observación y simulación

`get_renewal_times(n, beta=1, seed=32)` genera `n` gaps independientes
`Exp(beta)` de media `1/beta` y devuelve sus sumas acumuladas. Por ello el
primer tiempo es positivo. Cambie la semilla entre réplicas: el valor por
defecto genera siempre los mismos tiempos.

`CarmaModel.simulate(times, delta=0.01)` recibe los tiempos y devuelve **solo
los valores** `Y`, con la misma longitud. La simulación:

1. Inicia el estado en cero y aplica un burn-in de
   `20 / -max(Re(raíces de a))` unidades de tiempo.
2. Para cada intervalo entre observaciones divide su duración en
   `ceil(duración/delta)` pasos iguales. Así, cada intervalo termina
   exactamente en el siguiente tiempo observado y cada paso mide como máximo
   `delta`.
3. En cada paso de longitud `h`, pide un incremento `ΔL` al conductor y usa
   la actualización de Euler `X_siguiente = (I + h*A) X_actual + e_p*ΔL`.
4. Calcula `Y = bᵀ X` al final de cada intervalo.

El código exige que `delta` sea positivo y menor que el límite de estabilidad
de Euler calculado a partir de las raíces de `a`. **El método `simulate` no
valida los tiempos**; entregue un vector finito, unidimensional y
estrictamente creciente. El primer valor devuelto es el estado después del
burn-in: el simulador no avanza por `times[0]`, sino por los gaps sucesivos
`np.diff(times)`. Por tanto, los tiempos se usan con origen relativo a la
primera observación. El periodograma no cambia si se resta una constante a
todos los tiempos.

## Cómo funciona el estimador

El ajuste recibe dos vectores de igual longitud: `times` y `values`. El
periodograma comprueba que haya al menos tres observaciones finitas, que los
tiempos sean estrictamente crecientes y que los tamaños coincidan.

### 1. Tasa de observación

`beta` es la tasa de los gaps exponenciales, en unidades inversas de tiempo.
Si se entrega, se usa directamente. Si se pasa `beta=None`, se estima como:

```text
beta_hat = 1 / mean(diff(times))
```

La teoría supone que los tiempos renewal son independientes del proceso
CARMA. Un `beta_hat` calculado sobre gaps no exponenciales no valida ese
supuesto.

### 2. Periodograma irregular

Para cada frecuencia angular `u`, `irregular_periodogram` calcula:

```text
I_n(u) = |Σ_k values[k] * exp(-i*u*times[k])|² / (2*pi*n)
```

Si `center=True`, primero reemplaza `values` por
`values - mean(values)`, sin modificar el arreglo de entrada. El valor por
defecto de los métodos de ajuste es `center=False`. Se evalúa la suma en
bloques de hasta 4096 frecuencias; no se usa una FFT de malla regular.

### 3. Espectro bajo muestreo exponencial

`CarmaParameters.exponential_renewal_spectrum` calcula:

```text
phi(u) = beta*sigma2_l1/(2*pi) *
         [ (bᵀ Sigma b)/beta + |b(i*u)/a(i*u)|² ]
A Sigma + Sigma Aᵀ = -e_p e_pᵀ
```

El primer término entre corchetes es un pedestal espectral por el muestreo
aleatorio. El segundo contiene la dinámica del CARMA. `sigma2_l1` mide la
varianza del conductor `L(1)`, **no** la varianza marginal de `Y(t)`. En OU
estacionario de media cero, `Var[Y(t)] = sigma2_l1/(2*theta)`.

### 4. Integración y optimización

`TrapezoidalIntegration` crea una malla uniforme entre
`-frequency_limit` y `frequency_limit`. `frequency_points` debe ser impar y
al menos 33. Los pesos de integración incluyen `1/(1+u²)` y media
ponderación en los extremos.

En el ajuste CARMA general se normaliza el espectro unitario mediante
`s² = integral phi(u)/(1+u²) du` sobre la malla finita, se calcula
`g(u)=phi(u)/s²` y se maximiza aproximadamente:

```text
K_hat = integral log(g(u)) * I_n(u)/(1+u²) du
```

El programa minimiza internamente `-K_hat`. Para OU usa optimización escalar
acotada y una expresión analítica para la normalización de la forma espectral:

```text
pi/(2*theta*beta) + pi/[theta*(theta+1)]
```

Esa expresión integra sobre toda la recta; el criterio y la estimación final
de escala siguen usando la malla finita. Para CARMA general, el código usa
evolución diferencial y después L-BFGS-B; el vector optimizado está en el
orden `[a1, ..., ap, b0, ..., b(q-1)]`.

Por último, ambos métodos estiman la varianza del conductor comparando la
integral ponderada del periodograma con la del espectro teórico calculado
con `sigma2_l1=1`:

```text
sigma2_l1_hat = integral I_n(u)/(1+u²) du
                / integral phi_unit(u)/(1+u²) du
```

## API del estimador

```python
estimator = CarmaEstimator(p=1, q=0)

# Ruta recomendada para OU / CARMA(1,0).
ou_fit = estimator.fit_ou_exponential(
    times, values, beta=None, bounds=(0.05, 5.0),
    frequency_limit=20, frequency_points=4097, center=True,
)

# La ruta de despacho también permite seleccionar explícitamente OU.
ou_fit = estimator.estimate(
    times, values, beta=None, use_ou_method=True,
    frequency_limit=20, frequency_points=4097, center=True,
)
```

**Atención:** `estimate()` tiene `use_ou_method=False` por defecto. Incluso
con `p=1, q=0` toma entonces la ruta CARMA general. Si necesita límites de
`theta` distintos de `(0.05, 5.0)`, llame directamente a
`fit_ou_exponential(..., bounds=...)`: la ruta `estimate(...,
use_ou_method=True)` no reenvía su argumento `bounds` al ajuste OU.

Ejemplo de ajuste CARMA(2,1), suponiendo que `times` y `values` provienen de
una serie de ese orden y ya están disponibles:

```python
estimator = CarmaEstimator(p=2, q=1)
fit = estimator.fit_carma_exponential(
    times, values, beta=1.0,
    # Orden: a1, a2, b0.
    bounds=[(0.5, 6.0), (0.2, 8.0), (0.05, 2.0)],
    frequency_limit=20, frequency_points=4097,
    seed=2026, maxiter=300, center=True,
)
print(fit.params.a, fit.params.b_free, fit.sigma2_l1)
```

Los límites por defecto de la ruta general son `(0.05, 6)` para cada
coeficiente de `a` y `(0.05, 8)` para cada coeficiente libre de `b`. No son
universales y excluyen, por ejemplo, coeficientes `b` negativos. Proporcione
límites acordes con el modelo y la escala temporal.

`EstimationResult` contiene:

| Campo | Significado |
|---|---|
| `params.a`, `params.b_free` | Coeficientes estimados del CARMA |
| `sigma2_l1` | Varianza estimada de `L(1)` |
| `beta` | Tasa de observación usada o estimada |
| `objective` | Valor aproximado del criterio `K_hat` en el ajuste seleccionado |
| `success`, `message` | Estado y mensaje del optimizador seleccionado |
| `frequency_points` | Tamaño de la malla utilizada |

`success=True` indica terminación numérica del optimizador, no que el modelo
sea correcto ni que la estimación esté cerca del valor verdadero.
Para mallas grandes, `fit_carma_exponential(...,
periodogram_backend="finufft")` usa una transformada no uniforme rápida;
la opción por defecto `"direct"` conserva la suma explícita. FINUFFT se
solicita con precisión `1e-12` y un hilo por proceso para permitir réplicas
paralelas.

## Elección de la malla y costo

Si no se pasa `frequency_points`, v2 usa aproximadamente `10*n` puntos
(`10*n-1`, impar), con un máximo de 299 999 en la ruta OU. La ruta CARMA
general no aplica ese máximo. Una malla fija de 4097 puntos reproduce el
experimento de la Tabla 5.3, pero puede ser demasiado gruesa cuando el
horizonte `T = times[-1] - times[0]` crece.

Con límite `L` y `m` puntos, el paso de frecuencia es
`Delta_u = 2*L/(m-1)`. Como comprobación práctica, conviene comparar el
resultado con una malla para la cual `Delta_u*T <= pi`. Una elección más fina
es:

```python
T = times[-1] - times[0]
frequency_points = 2 * int(np.ceil(2 * frequency_limit * T / np.pi)) + 1
```

La v2 tiene una función que prepara una advertencia para mallas gruesas, pero
**los métodos de ajuste actuales no la invocan**. Revise la resolución y
repita el ajuste con más puntos para evaluar sensibilidad. El cálculo directo
del periodograma cuesta aproximadamente `O(n*frequency_points)` y el tamaño
de un bloque complejo puede acercarse a `16 * min(4096, m) * n` bytes, más
arreglos temporales. Para series muy largas, el valor por defecto puede ser
costoso en tiempo y memoria.

## Diagnóstico con autocorrelación

`sample_acf(values, max_lag)` centra los valores y calcula la ACF muestral
en retardos de observación. `renewal_acf(model, beta, max_lag)` calcula la
ACF teórica después de promediar las transiciones del estado sobre gaps
exponenciales. Usa la matriz
`P = beta * (beta*I - A)^(-1)` para un gap y sus potencias para retardos
sucesivos. Ambas funciones devuelven el valor uno en el retardo cero.

```python
from acf import renewal_acf, sample_acf

empirical = sample_acf(values, max_lag=20)
theoretical = renewal_acf(model, beta=1.0, max_lag=20)
print(empirical[:5], theoretical[:5])
```

`plot_acf_comparison` en `utils.py` muestra una gráfica interactiva con ambas
curvas. Para contrastar un ajuste, construya un modelo con los parámetros
estimados y use la tasa de observación correspondiente. La varianza del
conductor se cancela al normalizar la ACF, siempre que sea positiva.

## Repetir la Tabla 5.3

El script `simulations_experiment.py` reproduce el diseño Monte Carlo usado
para comparar v1, v2 y el documento:

```powershell
.\venv\Scripts\python.exe .\simulations_experiment.py
```

Por defecto usa `n = 100, 500, 1000`, 50 réplicas de Poisson compuesto con
intensidad 2 y saltos `N(0,1)`, y 30 réplicas de Variance Gamma simétrico
con `alpha=1` y rate Gamma 2. En todos los casos: `theta=1`, tasa de
muestreo `beta=1`, Euler `delta=0.01`, límite de frecuencia 20, 4097 nodos y
`center=False` porque ambos conductores tienen media cero. Cada réplica
recibe semillas reproducibles para tiempos y ruido.

Para una corrida breve:

```powershell
.\venv\Scripts\python.exe .\simulations_experiment.py --sizes 100 --compound-reps 1 --vg-reps 1
```

Los argumentos `--seed` y `--output` permiten cambiar la semilla base y la
ruta del CSV. `--workers 4` distribuye réplicas independientes entre cuatro
procesos. El script escribe `results/table53_v2.csv` con cada ajuste y
`results/table53_v2_summary.csv` con medias, RMSE y número de ajustes que
reportaron éxito. Cada celda impresa como `media (RMSE)` usa
`RMSE = sqrt(mean((estimación - valor_verdadero)^2))`. Cada réplica se agrega
al CSV al terminar; ejecutar de nuevo el mismo comando reanuda las réplicas
pendientes y actualiza el resumen al completar todas. Use otro nombre de
salida al cambiar la semilla o el diseño. Sin las semillas originales del
documento, las medias Monte Carlo no tienen por qué coincidir exactamente.

## Experimento CARMA(2,1): raíces reales

`simulations_experiment_carma21.py` repite el diseño anterior con un CARMA de
segundo orden. La opción predeterminada `--roots real` usa

```text
a(z) = z² + 0.8z + 0.15 = (z + 0.3)(z + 0.5)
b(z) = z + 0.08
```

Las raíces de `a` son `-0.3` y `-0.5`, por lo que el modelo es estable;
la raíz de `b` es `-0.08` y no cancela ningún factor de `a`. Los dos
conductores, sus varianzas verdaderas (`2` y `0.5`), los tamaños muestrales,
la tasa de observación y el paso de Euler son los mismos de la Tabla 5.3.
Para el ajuste se estiman `a1`, `a2`, `b0` y la
varianza del conductor; se usan límites `[(0.2, 2), (0.02, 0.6),
(0.01, 0.5)]`, 100 iteraciones máximas de evolución diferencial y un
refinamiento local. El periodograma se calcula con `center=False`. La malla
usa al menos 4097 nodos y, si el horizonte observado `T` lo requiere,
`2*ceil(2*20*T/pi)+1` nodos para resolver las oscilaciones del periodograma.

```powershell
.\venv\Scripts\python.exe .\simulations_experiment_carma21.py --workers 4
```

La corrida completa hace 500 réplicas para cada combinación de conductor y
`n = 100, 500, 1000` (3000 ajustes). Para una verificación rápida:

```powershell
.\venv\Scripts\python.exe .\simulations_experiment_carma21.py --sizes 100 --reps 2 --workers 2 --output results/carma21_smoke.csv
```

El archivo `results/carma21_v2_500_adaptive.csv` conserva las estimaciones de cada
réplica; `results/carma21_v2_500_adaptive_summary.csv` contiene media y RMSE de los
cuatro parámetros, número de optimizaciones exitosas y cuántos ajustes
terminaron cerca de un límite, más el rango de nodos usados. La opción
`--grid fixed` fuerza 4097 nodos y usa otro archivo de salida. Las semillas
se fijan por conductor, tamaño y
número de réplica. Al repetir exactamente el comando, el script reanuda
desde las filas ya guardadas. Use otro `--output` si cambia el diseño o la
semilla. Las medias y RMSE se calculan sobre todos los ajustes finitos,
incluidos los que terminan en un límite o cuyo optimizador no reporta éxito;
las dos cuentas permiten evaluar estos casos por separado.

La comparación con la Tabla 5.3 es metodológica: el documento usa un
CARMA(1,0), de modo que no existen valores de referencia publicados para
estos parámetros CARMA(2,1). La recuperación de `a2` y `b0` puede ser menos
precisa porque sus efectos en el espectro son parecidos para series cortas.
La corrida principal de 500 réplicas por escenario está resumida en
`results/carma21_v2_500_adaptive_report.md`. La primera corrida con malla
fija está en `results/carma21_v2_500_report.md`. Con `n=1000`, la malla
adaptativa reduce la RMSE de los cuatro parámetros en ambos conductores;
`a2` y `b0` siguen mostrando una asociación fuerte entre sus estimaciones.

### Extensión a 5000 observaciones

Para repetir el mismo diseño con 500 réplicas por conductor y `n=5000`:

```powershell
.\venv\Scripts\python.exe .\simulations_experiment_carma21.py --sizes 5000 --reps 500 --workers 8 --periodogram-backend finufft --output results/carma21_v2_n5000_adaptive.csv
```

La malla adaptativa utiliza aproximadamente 127 000 nodos para este tamaño.
`finufft` acelera el cálculo del periodograma sin reducir esa resolución;
en un piloto pareado, las estimaciones de los dos conductores difirieron
del cálculo directo en menos de `2e-9`. El CSV se puede reanudar con el
mismo comando. Si la máquina tiene menos memoria o procesadores, reduzca
`--workers`; esto cambia el tiempo de ejecución, no las semillas.
La tabla de resultados y la comparación con `n=1000` están en
`results/carma21_v2_n5000_adaptive_report.md`. Con 5000 observaciones,
las RMSE de `a2` y `b0` bajaron a aproximadamente 0.035–0.043 y las
medias de los cuatro parámetros quedaron cerca de sus valores verdaderos.

### Diagnóstico de normalidad asintótica

`asymptotic_normality_diagnostics.py` lee los CSV ya existentes y analiza
`sqrt(n)*(theta_hat-theta_0)` para `theta=(a1,a2,b0)`. Genera un CSV con
sesgo escalado, desviación estándar, asimetría, curtosis y una prueba
marginal de normalidad; también guarda gráficas Q-Q marginales y
conjuntas. El informe `results/carma21_asymptotic_normality_review.md`
contrasta los resultados con el Teorema 1 del paper y enumera los supuestos
y cálculos que todavía faltan. El teorema no incluye una normalidad
asintótica para la estimación separada de la varianza del conductor.

```powershell
.\venv\Scripts\python.exe .\asymptotic_normality_diagnostics.py
```

### Región admisible sin cancelaciones

Para CARMA(2,1), `a(z)` y `b(z)=z+b0` comparten una raíz exactamente cuando
`a(-b0)=a2-a1*b0+b0²=0`. El argumento opcional `coprime_margin` del
estimador restringe **ambas** etapas de optimización a
`a(-b0) >= coprime_margin`. Así, los límites originales se intersectan
con una región compacta sin cancelaciones. En el experimento se usa
`coprime_margin=0.02`; el valor verdadero tiene `a(-0.08)=0.0924`, por lo
que sigue siendo un punto interior. Esta restricción implementa la parte
de (H3) que faltaba para este modelo y, bajo muestreo exponencial, elimina
el contraejemplo de identificabilidad señalado en el análisis.

```powershell
.\venv\Scripts\python.exe .\simulations_experiment_carma21.py --sizes 1000 5000 --reps 500 --workers 8 --periodogram-backend finufft --coprime-margin 0.02 --output results/carma21_v2_coprime_1000_5000.csv
```

La corrida restringida usa un CSV separado. Su archivo
`carma21_v2_coprime_1000_5000.csv.design.json` guarda el diseño y evita
reanudarla con otro margen, semilla o malla. Sin
`--coprime-margin`, el script conserva el comportamiento anterior para
reproducir las tablas históricas.

Las 500 réplicas por conductor y por tamaño ya están en
`results/carma21_v2_coprime_1000_5000.csv`, con un resumen en
`results/carma21_v2_coprime_1000_5000_summary.csv`. El informe
`results/carma21_coprime_1000_5000_report.md` compara la corrida anterior
y explica qué concluye el diagnóstico de normalidad. Para regenerar los
CSV de diagnóstico y las gráficas Q-Q sin simular otra vez:

```powershell
.\venv\Scripts\python.exe .\asymptotic_normality_diagnostics.py --constrained
```

### Experimento con raíces complejas conjugadas

El mismo script admite `--roots complex`, que cambia los parámetros verdaderos
del polinomio autorregresivo a

```text
a(z) = z² + 0.8z + 0.32 = (z + 0.4 - 0.4i)(z + 0.4 + 0.4i)
b(z) = z + 0.08
```

Las raíces `-0.4 ± 0.4i` tienen parte real negativa. El valor verdadero
`a(-0.08)=0.2624` queda dentro de la región admisible con margen 0.02.
Se conservan los dos conductores, las semillas, los tiempos de observación,
los límites de búsqueda y el método de estimación del caso real. Los tiempos
coinciden por réplica. El burn-in depende de las raíces y consume distintos
incrementos de ruido, así que las trayectorias de Lévy no quedan pareadas.
El archivo de salida separado y sus metadatos impiden mezclar los dos
diseños al reanudar una corrida.

```powershell
.\venv\Scripts\python.exe .\simulations_experiment_carma21.py --roots complex --sizes 1000 5000 --reps 500 --workers 8 --periodogram-backend finufft --coprime-margin 0.02 --output results/carma21_complex_coprime_1000_5000.csv
```

Las estimaciones se guardan en
`results/carma21_complex_coprime_1000_5000.csv`, con un resumen en
`results/carma21_complex_coprime_1000_5000_summary.csv`. La comparación de
los dos regímenes de raíces está en
`results/carma21_real_vs_complex_report.md`.

Para completar la comparación con `n=100` y `n=500`, se usan 500 réplicas
por conductor y por configuración de raíces, con el mismo margen y método:

```powershell
.\venv\Scripts\python.exe .\simulations_experiment_carma21.py --roots real --sizes 100 500 --reps 500 --workers 4 --periodogram-backend finufft --coprime-margin 0.02 --output results/carma21_real_coprime_100_500.csv
.\venv\Scripts\python.exe .\simulations_experiment_carma21.py --roots complex --sizes 100 500 --reps 500 --workers 4 --periodogram-backend finufft --coprime-margin 0.02 --output results/carma21_complex_coprime_100_500.csv
```

Los archivos `_summary.csv` correspondientes contienen las medias y RMSE.
El informe comparativo reúne los cuatro tamaños muestrales. Para regenerar
los diagnósticos de normalidad en CSV para `n=100,500,1000,5000` (y las
gráficas Q-Q para `n=1000,5000`):

```powershell
.\venv\Scripts\python.exe .\asymptotic_normality_diagnostics.py --constrained
.\venv\Scripts\python.exe .\asymptotic_normality_diagnostics.py --complex
```

### Sensibilidad al límite y número de frecuencias

`frequency_sensitivity_carma21.py` usa el caso de Poisson compuesto,
`n=500` y raíces reales para estudiar por separado el límite de frecuencia
`U` y el número de nodos `m`. Para cada réplica simula **una** trayectoria
y ajusta el modelo en las doce mallas `U=10,20,50,100` ×
`m=4097,16385,65537`. Cada malla es uniforme en `[-U,U]`, con separación
`Delta_u=2U/(m-1)`. Conserva FINUFFT, el margen de coprimalidad 0.02, los
límites de parámetros y las semillas del experimento principal. La malla
adaptativa anterior con `n=500` y `U=20` usa aproximadamente 11.000–15.000
nodos según el horizonte observado; `m=16385` da una comparación fija
algo más fina.

```powershell
.\venv\Scripts\python.exe .\frequency_sensitivity_carma21.py --reps 500 --workers 8
```

Cada ajuste se guarda en
`results/carma21_cp_n500_frequency_sensitivity.csv`; el archivo `_summary.csv`
resume las medias, RMSE, ajustes próximos a límites y cambios pareados
respecto a la malla más fina del mismo `U`. La figura `_rmse.png` muestra
las RMSE de los cuatro parámetros frente a `U` para cada `m`.
El diseño queda registrado en `.csv.design.json` para reanudar sin mezclar
configuraciones. El análisis está en
`results/carma21_cp_n500_frequency_sensitivity_report.md`.

## Límites actuales

- El método espectral identifica parámetros dinámicos y varianza del
  conductor a partir de información de segundo orden; no identifica por sí
  solo la familia de Lévy ni todos sus parámetros distributivos.
- No se calculan errores estándar ni intervalos de confianza. La proximidad
  entre estimaciones de corridas distintas debe evaluarse con su variabilidad
  Monte Carlo y con diagnósticos del modelo.
- La simulación de estado usa Euler. Disminuir `delta` puede reducir el error
  de discretización, pero aumenta el costo.
- Los supuestos de observación renewal exponencial, independencia entre
  tiempos y proceso, estabilidad y media cero deben revisarse antes de
  interpretar el ajuste.
- La ruta general puede ser lenta o encontrar óptimos locales; sus límites,
  semilla, número de iteraciones y malla de frecuencias influyen en el
  resultado.
