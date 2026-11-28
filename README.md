# vMAR.MLP.RL — Aprendizaje por refuerzo neuronal diferencial

**Investigador y autor:** Rubén Alexander More Valencia. Ecosistema científico **DSNeuralRNAS**. Distribución candidata a revisión pública `0.0.1`, licencia MIT.

**Estado:** carpeta fuente preparada para subir a GitHub. Su publicación y la
etiqueta de versión final requieren verificar los puntos de
[`docs/RELEASE_CHECKLIST.md`](docs/RELEASE_CHECKLIST.md), en particular el
contacto real del mantenedor, una instalación limpia y la regeneración de las
ayudas `.Rd` del paquete R.

Esta biblioteca extiende de forma **opcional** el núcleo `vMAR.MLP`. Sus propósitos son estudiar decisiones secuenciales sobre sistemas dinámicos, aprender funciones de valor con redes neuronales, conservar memoria de experiencias, observar las trayectorias de aprendizaje y evaluar políticas congeladas frente a referencias independientes.

## Arquitectura

| Carpeta | Contenido |
| --- | --- |
| `C23/` | Biblioteca estática, biblioteca dinámica `.dylib` e interfaz pública |
| `R/` | Paquete matemático R con roxygen2, testthat y contratos de aprendizaje |
| `python/` | Consumidor Python de todas las familias funcionales RL de esta distribución |
| `g11r_examples/` | Cinco escenarios, entrenamiento y estudios de correspondencia |
| `docs/` | API, formalización matemática y evidencias reproducibles |

Los integradores diferenciales permanecen en `vMAR`; los modelos neuronales y sus parámetros permanecen en `vMAR.MLP`; esta extensión añade operaciones RL. La memoria de experiencias se mantiene separada de la memoria neuronal dinámica de `vMAR`.

## Funcionalidad disponible

1. Objetivos de Bellman con tratamiento explícito de terminal y truncado.
2. Máscaras de acciones y políticas ε-greedy reproducibles.
3. Redes multicapa configurables, evaluación de valores y gradientes.
4. Entrenamiento diferencial Euler/RK4 utilizando el núcleo C23.
5. Red objetivo congelada y sincronización de parámetros programada.
6. Registro de transiciones y memoria acotada de experiencias.
7. Simulación de episodios y evaluación independiente sin entrenamiento.
8. Trayectorias de pérdida, error temporal y parámetros.
9. Cinco aplicaciones dinámicas: exploración, reservorio, regímenes, fábrica y rescate.

## Instalación C23 en CLion (macOS)

Coloca las carpetas `vMAR`, `vMAR.MLP` y `vMAR.MLP.RL` dentro del mismo directorio. Desde `vMAR.MLP.RL`:

```sh
cmake -S C23 -B build-vmar-mlp-rl \
  -DCMAKE_BUILD_TYPE=Debug \
  -DVMAR_MLP_RL_BUILD_SHARED=ON \
  -DVMAR_MLP_RL_MLP_SOURCE_DIR="$(pwd)/../vMAR.MLP"
cmake --build build-vmar-mlp-rl
ctest --test-dir build-vmar-mlp-rl --output-on-failure
```

## RStudio

Abre `R/` como directorio del paquete, con `vMAR.Core` y `vMAR.MLP` instalados:

```r
devtools::document()
devtools::test()
devtools::check()
```

## Python como consumidor

La biblioteca compartida C23 permite ejecutar redes configurables, gradientes, entrenamiento, decisiones y simulaciones desde Python:

```sh
python3 -m pip install -e python
export VMAR_MLP_RL_LIBRARY="$(pwd)/build-vmar-mlp-rl/libvmar_mlp_rl.dylib"
python3 -m unittest discover -s python/tests -v
python3 python/examples/complete_consumer.py
```

El ejemplo `python/examples/complete_consumer.py` reproduce los cinco escenarios y una secuencia neuronal con memoria de experiencias y sincronización de la red objetivo. Para una guía detallada de la API consulta [`python/README.md`](python/README.md). En Python/C23 las acciones empiezan en 0; en R, en 1.

## Evidencia científica y limitaciones

En los resultados reportados por el investigador, la cadena de recompensa diferida alcanzó 0.90 con política aprendida frente a −0.60 de la fija. En el reservorio, la aprendida igualó a la fija (−9.36). En fábrica, la aprendida **empeoró** (−24.80 frente a −19.20 de la fija).

La correspondencia numérica C23–R y la ejecución desde Python validan el alcance comprobado; **no justifican afirmar que el mecanismo sea universalmente superior**. Se mantienen abiertas las investigaciones sobre robustez, cambios de régimen y eventual integración con `vMAR.ML` (metaaprendizaje).

## Autoría y publicación

Licencia MIT y autoría de Rubén Alexander More Valencia. `CITATION.cff` permite la referencia del software; `NEWS.md` conserva los cambios y limitaciones. Antes de la publicación definitiva sustituye el correo provisional `ruben@example.org` del `R/DESCRIPTION` por el contacto real aprobado. El núcleo histórico no debe ser sustituido por versiones anteriores durante la integración.

Para contratos detallados consulta [`docs/API_MATRIX.md`](docs/API_MATRIX.md) y para pruebas y resultados [`docs/VALIDATION_EVIDENCE.md`](docs/VALIDATION_EVIDENCE.md).

Para comenzar en Google Colab desde cero, consulta
[`docs/COLAB_AND_PYTHON.md`](docs/COLAB_AND_PYTHON.md). Para discusión de los
resultados positivos y negativos, consulta
[`docs/SCIENTIFIC_RESULTS.es.md`](docs/SCIENTIFIC_RESULTS.es.md).
