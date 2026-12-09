# Tabla 5.3 con 500 réplicas por caso — v2

Cada celda muestra **media (RMSE)**. La columna «Documento» corresponde a la
tabla proporcionada por el usuario, que usó 50 réplicas de Poisson compuesto y
30 de Variance Gamma por tamaño. La columna «v2» usa 500 réplicas por cada una
de las seis combinaciones, para un total de 3.000 ajustes.
Aquí `RMSE = sqrt(mean((estimación - valor verdadero)^2))`.

| Conductor | n | Parámetro | Documento | v2: 500 réplicas |
|---|---:|---|---:|---:|
| Poisson compuesto | 100 | θ | 1.089 (0.751) | 1.131 (0.574) |
| Poisson compuesto | 100 | σ²_L | 2.246 (1.607) | 2.237 (1.386) |
| Poisson compuesto | 500 | θ | 1.040 (0.259) | 1.009 (0.250) |
| Poisson compuesto | 500 | σ²_L | 2.103 (0.586) | 1.998 (0.596) |
| Poisson compuesto | 1000 | θ | 1.002 (0.216) | 0.988 (0.243) |
| Poisson compuesto | 1000 | σ²_L | 2.003 (0.530) | 1.986 (0.557) |
| Variance Gamma | 100 | θ | 1.174 (0.926) | 1.181 (0.646) |
| Variance Gamma | 100 | σ²_L | 0.578 (0.503) | 0.573 (0.351) |
| Variance Gamma | 500 | θ | 1.026 (0.267) | 1.010 (0.238) |
| Variance Gamma | 500 | σ²_L | 0.497 (0.149) | 0.504 (0.153) |
| Variance Gamma | 1000 | θ | 1.003 (0.191) | 1.000 (0.227) |
| Variance Gamma | 1000 | σ²_L | 0.491 (0.128) | 0.499 (0.135) |

Los parámetros verdaderos son θ = 1 y σ²_L = 2 para Poisson compuesto o
σ²_L = 0.5 para Variance Gamma. Todas las medias con n = 500 y n = 1000 se
mantienen cerca de esos valores. Las diferencias de RMSE más visibles frente
al documento aparecen con n = 100; sus tablas se basan en solo 50 o 30
réplicas por caso y no se conocen las semillas originales.

## Configuración y reproducibilidad

- Tiempos renewal con gaps Exp(β=1), independientes del conductor.
- Poisson compuesto con intensidad 2 y saltos N(0,1), o diferencia de dos
  procesos Gamma independientes con shape por tiempo 1 y rate 2.
- Simulación CARMA(1,0) con Euler de paso máximo 0.01.
- Estimador OU de v2 con β conocido, rango angular [-20,20], 4097 nodos,
  límites de θ `(0.05,5.0)` y `center=False`.
- Semilla base 20261126 y semillas distintas para tiempos y conductor en cada
  réplica. El procesamiento se hizo con cuatro procesos independientes.
- Las 3.000 filas son únicas, finitas y reportan `success=True`. Las 240
  réplicas correspondientes al experimento previo de 50/30 por caso
  coinciden exactamente con aquella corrida.

Comando ejecutado desde la raíz de v2:

```powershell
.\venv\Scripts\python.exe -B simulations_experiment.py --compound-reps 500 --vg-reps 500 --workers 4 --output results\table53_v2_500.csv
```

Los ajustes individuales están en `table53_v2_500.csv`; las seis filas de
resumen están en `table53_v2_500_summary.csv`. El script guarda cada réplica
al terminar y puede reanudar una corrida interrumpida con el mismo comando.

`success=True` confirma terminación numérica del optimizador. La malla fija
de 4097 nodos reproduce la configuración del documento; para horizontes
largos puede ser gruesa, por lo que una evaluación de sensibilidad a la
resolución sería un experimento distinto.
