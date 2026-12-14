# Protocolo de validación biológica de la PoC

La demo evalúa una fotografía por consulta y propone un género entre los diez del subconjunto FungiTastic v002. El estudio de FungiTastic distingue la clasificación con un conjunto fijo de clases del reconocimiento en conjunto abierto. La PoC cubre la primera tarea. [Catálogo de v002](../data/versions/v002/classes.csv) · [Publicación de FungiTastic](https://arxiv.org/abs/2408.13632)

## Captura e interpretación

1. Encuadra un solo ejemplar con luz suficiente. Acerca la cámara hasta distinguir los detalles sin recortar el borde ni la base visible.
2. Si la primera foto queda borrosa, oscura o deja detalles fuera del encuadre, toma otra. Prueba una vista lateral o inferior si se puede fotografiar en el sitio. Cuando el ejemplar tiene sombrero, la superficie inferior puede mostrar láminas, poros u otras estructuras. Evalúa cada toma como una consulta nueva del mismo ejemplar. [Guía de observaciones de iNaturalist](https://help.inaturalist.org/en/support/solutions/articles/151000197160-how-to-make-an-observation-with-the-inaturalist-iphone-app) · [British Mycological Society](https://cf.britmycolsoc.org.uk/www/docs/How_to_Make_a_Spore_Print_-_BMS_2024.pdf)
3. Lee el nombre principal como «Género sugerido». Las alternativas corresponden a los siguientes géneros ordenados según la puntuación del modelo. Los porcentajes son puntuaciones relativas dentro de las diez clases. Una foto de un género ajeno también puede recibir una de esas etiquetas.
4. Mantén visible el aviso «La sugerencia se limita a 10 géneros. No la uses para decidir si un hongo se puede comer». El aviso aplica a todos los resultados, incluso cuando el modelo asigna una puntuación alta. [California Department of Public Health](https://www.cdph.ca.gov/programs/ccdphp/deodc/ehib/pages/eis/poisonous-mushrooms.aspx)

## Pruebas propuestas para la demo

Usar fotos de referencia con género revisado de forma independiente. Registrar para cada caso el modelo, la fotografía, la referencia, los géneros sugeridos y sus puntuaciones. El protocolo describe casos por ejecutar en el teléfono.

| Caso | Qué comprobar |
| --- | --- |
| Ejemplar de un género del catálogo, con foto nítida | La cámara entrega la foto y la evaluación muestra géneros del catálogo. Registrar si el género de referencia está primero o entre las alternativas. |
| Mismo ejemplar desde dos ángulos | Cada foto produce su propio resultado. Registrar cambios en el orden y en las puntuaciones sin escoger el resultado más favorable. |
| Hongo de un género ajeno al catálogo y objeto no fúngico | Registrar las sugerencias que emite el clasificador cerrado. El alcance de diez géneros y el aviso siguen visibles si aparece un resultado. |
| Foto movida, oscura o con varios ejemplares | Registrar posibles variaciones y comprobar que se puede retomar la captura. Una imagen decodificable de baja calidad puede generar un resultado. |
| Cancelación de captura o imagen ilegible | La app permite reintentar y mantiene la captura cancelada o el error claramente separados de un resultado de clasificación. |

La métrica de validación por observación de FungiTastic puede incluir varias imágenes de un mismo registro. Para estimar el rendimiento del flujo Android, evaluar fotos individuales tomadas con teléfonos y reservar ejemplares que no hayan intervenido en el ajuste del modelo.
