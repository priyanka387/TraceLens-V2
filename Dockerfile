FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY demo ./demo
COPY tests ./tests
RUN pip install --no-cache-dir -e ".[dev]"

# Default: run the test suite. Override to run the demo and verify the gates:
#   docker run --rm tracelens sh -c "python demo/run_demo.py && python demo/check_gates.py"
CMD ["python", "-m", "pytest", "-q"]
