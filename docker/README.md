# Локальная серия на GPU

Команды выполняются из корня репозитория в PowerShell. Нужны Docker с поддержкой NVIDIA и доступ к публичным репозиториям курса и MuJoCo Menagerie. Сцену и учебный код сборка берёт из тех же ревизий, что и при измерениях. Для исходных запусков они были скачаны на хост и скопированы в образ. Этот рецепт получает их при сборке.

```powershell
docker build -f docker/Dockerfile -t panda-repro:gpu .
$folder = New-Item -ItemType Directory -Force gpu-reproduction
New-Item -ItemType Directory -Force gpu-reproduction/runtime, gpu-reproduction/results | Out-Null
docker run --rm --gpus all --shm-size=512m -e XLA_PYTHON_CLIENT_MEM_FRACTION=0.56 --mount "type=bind,source=$($folder.FullName)\runtime,target=/job/runtime" --mount "type=bind,source=$($folder.FullName)\results,target=/job/results" panda-repro:gpu qpos_strong gripper_box_zero baseline
```

По умолчанию запускаются два изменения весов и отдельный контрольный baseline. Последним аргументом можно оставить одно имя эксперимента. Для независимого повторения выберите новую выходную папку, иначе скрипт повторно использует уже завершённое обучение. Результаты окажутся в `gpu-reproduction/results`, полные журналы и чекпоинты — в `gpu-reproduction/runtime`. Модели и логи других пользователей не загружайте.

Повторяемость проверяется на фиксированных seed, но версии драйвера и недетерминированные операции GPU могут влиять на полученные веса. Изменять число сред для этой серии нельзя — скрипт проверяет, что их 4096. Визуализация одного эпизода выполняется после измерений, при недоступности EGL численные результаты сохраняются.
