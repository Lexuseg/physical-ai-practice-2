# Поиск параметров PandaPickCube

| Параметр | Файл или способ доступа | Имя ключа или флага | Значение по умолчанию |
|---|---|---|---|
| `num_envs` | `train.py` → `parse_args()` → `device_utils.default_num_envs()` | `--num_envs` | Аргумент `None` включает автовыбор. CUDA — 4096, CPU и MPS — 64. |
| `learning_rate` | `config.py` → `build_runner_cfg()` → `manipulation_params.rsl_rl_config("PandaPickCube")` | `cfg_dict["algorithm"]["learning_rate"]` | 0,001 в начале, затем действует расписание `adaptive`. |
| `max_iters` | `train.py` → `parse_args()`, далее `runner.learn(num_learning_iterations=args.max_iters)` | `--max_iters` | 1001. Скрипт переопределяет библиотечный `max_iterations`. |
| `gripper_box` | `registry.get_default_config("PandaPickCube")` → `pick.py` → `default_config()` | `env_cfg.reward_config.scales.gripper_box` | 4,0 |

## Роль в цикле обучения

- **Среда.** Количество копий определяет объём выборки на одну итерацию. Каждая копия даёт 40 переходов.
- **Алгоритм.** Число итераций задаёт бюджет обучения. Скорость обучения задаёт величину шага оптимизатора.
- **Задача.** Вес `gripper_box` задаёт ценность сближения с кубом. Изменять его нужно до создания среды. В исходной функции этот вклад равен `4 × (1 − tanh(5d))`, где d — расстояние от захвата до куба в метрах.

Значения сверены с учебным репозиторием [ap-physicalai-1](https://git.sourcecraft.dev/practicum/ap-physicalai-1.git), коммит `70ea0fe0e039846126bd0f87f38738b710a0d515`, и версией [playground 0.1.0](https://pypi.org/project/playground/0.1.0/) из Dockerfile курса. В пакете использованы файлы `mujoco_playground/config/manipulation_params.py` и `mujoco_playground/_src/manipulation/franka_emika_panda/pick.py`.
