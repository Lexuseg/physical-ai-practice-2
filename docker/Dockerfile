FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics OMP_NUM_THREADS=2
RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libegl1 libglfw3 libglib2.0-0 libgl1-mesa-dri && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
COPY requirements.txt .
RUN pip install --no-cache-dir --retries 6 --timeout 150 -r requirements.txt "jax[cuda12]==0.6.2" && pip check
ARG SOURCE=70ea0fe0e039846126bd0f87f38738b710a0d515
ARG ASSETS=1b86ece576591213e2b666ebf59508454200ca97
RUN git clone --no-checkout https://git@git.sourcecraft.dev/practicum/ap-physicalai-1.git /tmp/course && \
    git -C /tmp/course checkout "$SOURCE" -- train.py inference.py device_utils.py config.py && \
    cp /tmp/course/*.py /workspace/
RUN git init /tmp/models && git -C /tmp/models remote add origin https://github.com/google-deepmind/mujoco_menagerie.git && \
    git -C /tmp/models fetch --filter=blob:none --depth 1 origin "$ASSETS" && \
    git -C /tmp/models checkout "$ASSETS" -- franka_emika_panda && \
    mkdir -p /usr/local/lib/python3.12/site-packages/mujoco_playground/external_deps/mujoco_menagerie && \
    cp -R /tmp/models/franka_emika_panda /usr/local/lib/python3.12/site-packages/mujoco_playground/external_deps/mujoco_menagerie/
WORKDIR /job
COPY run.py docker/evaluate_policy.py docker/local_experiment.py ./
ENTRYPOINT ["python", "-u", "local_experiment.py"]
CMD ["qpos_strong", "gripper_box_zero", "baseline"]
