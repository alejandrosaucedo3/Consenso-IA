# Protocolo operativo Consenso IA — v1.0
**Aprobación operativa solicitada por Alejandro · 19 de diciembre de 2026**  
Ámbito: Powerball y Mega Millions, seguimiento exclusivamente experimental virtual. Este procedimiento es obligatorio para cada consulta y tarea recurrente del proyecto; no cambia los algoritmos, pesos, semillas ni reglas pre-registradas.

## 1. Punto de partida: GitHub, nunca la memoria del chat
Repositorio canónico: `alejandrosaucedo3/Consenso-IA`, rama `main`.
- V1 (protocolo `virtual-v1`): `prospective/{powerball,megamillions}/AAAA-MM-DD.json`. Esperar 15 grupos de cinco líneas (75 posiciones): 13 métodos base y `ensemble_three`, `ensemble_all`.
- V2: `prospective_v2/{powerball,megamillions}/AAAA-MM-DD.json`. Cuatro líneas por grupo; número de grupos según la versión real, comparadores y condición de stacking. No confundir los comparadores V1 con nuevas predicciones independientes.
- Auditoría V2: `audit/consenso-v2/{powerball,megamillions}/latest.json` y `cut-10.json`, `cut-25.json`, `cut-50.json`, `cut-100.json` cuando existan.
- Auditoría retrospectiva original: `audit/individual-selections/retrospective-predictions.json` y `audit/individual-selections/consensus-rankings.json`. Mantener congelada y separada.
- Registro maestro de consulta de ChatGPT: `Registro_maestro_lineas_2026-12-19.md`, Library ID `libfile_f16c90b0a16c81918a6f63397b86d1f3`. Es respaldo y bitácora, no sustituye los JSON canónicos.

## 2. Recuperación obligatoria y fallbacks
1. Identificar lotería y fecha objetivo exactas (fecha oficial del sorteo en hora del Este de EE. UU.); buscar por ruta exacta en GitHub Contents, rama main, no por los nombres de conversaciones.
2. Si la ruta no existe, comprobar rama, calendario, nombres de carpetas, archivos vecinos; buscar en GitHub, historial/commits de la ruta, estado de Actions y artefactos correspondientes al run real (V1: `prospective-frozen-records`, `prospective-part-*`, `prospective-input`; V2: archivos congelados/commits).
3. Si el conector falla, intentar la URL GitHub original y raw/descarga autenticada cuando esté disponible; si sigue sin funcionar, consultar el registro maestro y otros archivos de respaldo con procedencia verificable. No exigir al usuario reenviar lo que ya existe.
4. Distinguir: 404 confirmado, permisos/conector, ejecución en curso, fallo de job, resultado oficial pendiente, cierre anterior al plazo. Si se recupera un artefacto, cotejarlo con su run/commit previo; no confundir partes incompletas ni artefactos posteriores con archivo congelado.
5. Si faltan líneas antes del plazo, verificar la ejecución programada, reintentar jobs fallidos cuando esté permitido y sea aplicable, o solicitar únicamente la intervención concreta que bloquee el dispatch. Tras el plazo, jamás recrear líneas como si fueran prospectivas: registrar fecha faltante como **no evaluable** y continuar con el siguiente sorteo; mostrar rutas, métodos intentados, run/error y próxima acción. No concluir simplemente «no encontré las líneas».

## 3. Validación antes de puntuar
- Verificar game, target, data_cutoff = sorteo inmediatamente anterior, generated_utc y deadline_et (20:00 ET en los scripts actuales); verificar fecha efectiva del commit/artefacto anterior al plazo cuando sea accesible. Si una fecha/identidad no se puede demostrar, marcarla provisional.
- Verificar SHA-256 del JSON sin su campo sha256, usando la serialización canónica del generador, y blob/commit de GitHub; V2 debe referenciar el hash del V1 de su misma fecha.
- V1: 15 grupos, cinco combinaciones diferentes dentro de cada método, seis números por línea. V2: cuatro por grupo, conservar todos los grupos incluidos; stacking solo si el protocolo lo permite. Powerball blancos 1–69 y especial 1–26; Mega Millions blancos 1–70, especial 1–24 bajo reglas vigentes desde abril 2025. Blancos únicos en cada línea. Duplicados entre grupos se registran y no se atribuyen como evidencia independiente.
- No reescribir ni borrar pronósticos originales, aunque una comparación posterior encuentre errores.

## 4. Resultados oficiales y evaluación
1. Obtener resultados y fecha de https://www.powerball.com/ y https://www.megamillions.com/winning-numbers ; corroborar con una lotería estatal oficial (p. ej. resultados históricos de NY Lottery / data.ny.gov). Verificar cambios de calendario, reglas y premios. Nunca usar una predicción generada como resultado ganador.
2. Por cada línea congelada: intersección de cinco blancos con blancos oficiales y coincidencia de bola especial separada. Registrar método, índice, combinación, aciertos, fecha, fuente y hash. Evaluar categorías oficiales incluso premios menores; mostrar premios hipotéticos sin confundirlos con cobros reales. Indicar Power Play o multiplicador Mega Millions desconocido; usar mínimo verificable y especificarlo.
3. Comparar V1 (75 posiciones) y V2 por separado; distinguir duplicados, líneas únicas y comparadores. Actualizar distribución 0–5, especiales, cobertura, métricas por método, acumulado por lotería, control aleatorio a igual número de líneas y evaluación con corrección prevista; no proclamar significancia no calculada.
4. Guardar evaluación V1 separada e idempotente en `audit/operational/{game}/AAAA-MM-DD.json` (o actualizar únicamente el informe de esa fecha si cambia la evidencia, preservando el historial del commit). Usar informes automáticos V2 existentes y, si corresponde, añadir una referencia desde el informe operativo. No editar `prospective/` ni `prospective_v2/` para puntuar. Antes de crear, verificar existencia; al guardar comprobar la lectura y hash del registro citado. Si no hay escritura, dejar evidencia en registro maestro/pedir acceso concreto.
5. Avisar una sola vez por fecha/serie; si hay categoría de premio, destacar método, línea, aciertos y valor virtual. Si falta resultado oficial o workflow en curso no inventar ni duplicar aviso. Si hay error terminal tras intentos razonables, comunicar el bloqueo con diagnóstico y próximo paso.

## 5. Generación de la siguiente fecha vía GitHub Actions
- Workflow V1: `.github/workflows/prospective-15.yml` (cron 15:00 y 18:00 UTC, y workflow_dispatch). Ejecuta `prospective_generate.py` / `prospective_methods.py`: prepara histórico oficial por reglas actuales; entrenamientos/inferencias Chronos, TimesFM, TimesFM3 y 10 métodos restantes; combina y congela 75 líneas. Si ya existe el archivo válido, **no regenerar ni sobrescribir**.
- Workflow V2: `.github/workflows/consenso-v2.yml` (cron 01:25, 13:25, 15:25, 17:25, 19:25, 21:25, 23:25 UTC y workflow_dispatch). Ejecuta tests y `consenso_v2.py`; deriva estrategias de V1, evalúa y guarda auditoría. Mantener pesos/semillas y corte de piloto.
- Confirmar que el histórico llega al sorteo anterior, revisar jobs/logs, outputs y commit definitivo; si la próxima fecha ya tiene pronósticos completos, leer y verificar, no inventar una nueva ejecución. Si falta, comprobar programaciones, reintento de jobs fallidos si disponible antes del plazo; si no hay herramienta de dispatch, informar puntualmente cómo lanzarlo y revisar la próxima ejecución. No afirmar que ejecutó si solo se consultó una tarea.
- Para la siguiente fecha entregar las cinco líneas de cada consenso V1, las cuatro por estrategia V2 cuando corresponda, enlace al JSON con todas las líneas, ranking top 20 blancos de los 13 métodos base (65 líneas, sin recontar ensembles), ranking de especiales y cambios frente a fecha anterior. Mostrar estado y versión, no recomendar compras o apuestas.
- Guardar pronóstico antes del sorteo con timestamp, hash y referencia directa; conservar resultados históricos por separado. No modificar modelos por un resultado aislado. Usar los cortes 10,25,50,100 y fin del piloto de tres sorteos por lotería para revisar metodología, sin atribuir ventaja predictiva a simples coincidencias.

## 6. Checklist de cierre obligatorio de cada ciclo
- [ ] Fechas oficiales y último resultado confirmado.
- [ ] JSON previo V1 de 75 líneas recuperado, validado y enlazado; V2 si pertenece a esa evaluación.
- [ ] Todas las líneas puntuadas, categorías verificadas y duplicados anotados; evaluación guardada por fecha.
- [ ] Pronóstico siguiente verificado o en ejecución real identificada; guardado/congelado antes de deadline.
- [ ] Enlaces, hashes, fuentes, métricas y estados reportados; no informe duplicado.
- [ ] Cualquier falta indica paso exacto, intentos, causa, responsable y siguiente comprobación; nunca inventar números ni cerrar como completo un ciclo incompleto.

## 7. Estado y responsabilidad
La tarea **Consenso IA por sorteo** coordina V1 y el reporte principal; **Consenso IA 2.0 — piloto** mantiene las estrategias V2 separadas. Las tareas legacy **Consenso IA 1.0** y **Predicciones Times FM** deben consultar este protocolo, preservar sus series históricas distintas y usar los JSON de GitHub como fuente de nuevas líneas verificadas. Evitar notificaciones duplicadas. Los horarios configurados no cambian con este documento.

En un sorteo justo todas las combinaciones válidas individuales tienen la misma probabilidad de premio mayor. Este es un experimento virtual; no prueba una ventaja sobre el azar ni garantiza resultados.


## 8. Complemento obligatorio: análisis propio de ChatGPT (19 dic. 2026)
GitHub es la fuente canónica **solo de las series GitHub** V1/V2. No reemplaza el análisis independiente de ChatGPT. El documento `Protocolo_ChatGPT_Consenso_integral.md` está guardado en la carpeta privada del proyecto Mega millions y power ball, junto con `consenso_chatgpt_local.py` y los registros fechados `{game}_{fecha}_chatgpt-local-1.1.json`. La tarea Consenso IA 1.0 ejecuta esa serie separada, con 14 métodos locales (42 líneas por lotería), cuatro consensos locales y cuatro finales cruzados. El cruce normaliza 50% los 13 métodos locales sin control y 50% los 13 métodos base de GitHub V1 (no recontar ensembles, controles ni V2). V2 permanece comparador separado. Validar originales de ambos sistemas por fecha y conservar evaluaciones y top-20 de cada uno; no reconstruir Legacy ni sustituirlo con líneas posteriores. Las instrucciones de §7 sobre usar GitHub para nuevas líneas se aplican únicamente a series GitHub y no anulan el protocolo independiente. No cambiar algoritmos registrados durante el piloto.

## 9. Decisión final de cartera (consenso-decision-1.0)
Después del cruce, comparar las cuatro líneas de la decisión anterior con las cuatro candidatas actuales. Mantener coincidencias, empates o mejora menor al 10% de la puntuación relativa de consenso, y reemplazar solamente si la candidata mejora al menos 10% (estrictamente superior) y no duplica otra línea seleccionada. La puntuación es función de votos normalizados, no de probabilidades reales de premio. La decisión se ejecuta y guarda en Library por la tarea local de ChatGPT con `decision_consenso.py`; conservar los originales prospectivos de V1/V2 y no reescribir decisiones previas. Mantener regla durante el piloto de tres sorteos, registrar motivo y cuatro líneas finales con estado; evaluar después sin prometer ventaja predictiva.
