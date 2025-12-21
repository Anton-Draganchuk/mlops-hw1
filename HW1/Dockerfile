FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake \
    && rm -rf /var/lib/apt/lists/*

COPY . .

RUN pip install --upgrade pip
RUN pip install build scikit-build-core pybind11 numpy

# Step 4: сборка wheel
RUN python3 -m build

# установка пакета из wheel
RUN pip install dist/*.whl

# Step 5: по умолчанию запускаем тесты
CMD ["python", "tests/run_tests.py"]