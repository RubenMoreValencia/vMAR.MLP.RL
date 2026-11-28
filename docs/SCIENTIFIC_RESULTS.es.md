# Evidencia científica preservada — vMAR.MLP.RL

**Investigador:** Rubén Alexander More Valencia. **Versión:** 0.0.1
(candidata experimental). Se documentan observaciones del investigador,
no resultados de una nueva ejecución en este paquete.

## Resultados representativos

| Sistema | Política fija | Referencia de un paso | Política aprendida | Interpretación |
| --- | ---: | ---: | ---: | --- |
| Cadena con recompensa diferida | −0.60 | 0.90 | **0.90** | La política aprendida igualó la referencia y mejoró la fija. |
| Reservorio perturbado | −9.36 | −10.84 | **−9.36** | Igualó la fija; no mejoró su recompensa. |
| Fábrica perturbada | **−19.20** | −8.40 | −24.80 | **Regresión:** la política aprendida fue inferior a ambas comparaciones. |

Son recompensas específicas de los entornos simulados. No se comparan con
un valor universal ni se trasladan a otros dominios sin definir la función
de recompensa, los estados y las perturbaciones.

## Correspondencia C23–R

Los registros históricos del desarrollo documentaron:

- Recuperación matemática G1.1-R: 68 coordenadas, 0 diferencias fuera de tolerancia.
- Entrenamiento neuronal R–C23: 2465 coordenadas; máximo absoluto `2.78e-17`.
- Trayectoria neuronal RL02: máximo por coordenada `4.990e-13`;
  máximo de trayectoria paramétrica `1.110e-16`.
- Dos sistemas dinámicos RL: máximo de las métricas comparadas `2.685e-10`.
- Paquete R de RL: 24 afirmaciones de prueba aprobadas y cero omisiones en
  la ejecución con fixture configurado; `R CMD check` reportado sin errores,
  advertencias ni notas.

**La correspondencia mide equivalencia computacional en esos contratos**, no
desempeño óptimo de políticas, generalización ni causalidad atribuible a la
memoria o el control neuronal. La reproducción independiente de estos
resultados exige conservar sus fixtures, versiones y configuraciones.

## Lecciones de arquitectura

1. Conservar Euler/RK4, estados, memoria neuronal y control en vMAR/vMAR.MLP.
2. Mantener replay de experiencias y sincronización de red objetivo en RL.
3. Evaluar políticas congeladas frente a políticas fijas y referencias.
4. Registrar pérdidas, error de diferencias temporales, parámetros y recompensas.
5. Preservar explícitamente los casos positivos, neutros y negativos.

Esta distribución aporta contratos reutilizables y una base experimental
para futuras investigaciones sobre control y metaaprendizaje (`vMAR.ML`),
pero no declara eficacia universal.
