import json
import math

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from model import INPUT, NAME, OUTPUT, VERSION, predict

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
MODEL_PATH = f"/v2/models/{NAME}"
VERSION_PATH = f"{MODEL_PATH}/versions/{VERSION}"


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


@app.get("/v2")
async def server_metadata():
    return {"name": "iris-server", "version": "1.0", "extensions": []}


@app.get("/v2/health/live")
async def live():
    return {"live": True}


@app.get("/v2/health/ready")
async def ready():
    # Модель загружается до того, как Uvicorn начинает принимать запросы.
    return {"ready": True, "live": True}


@app.get(MODEL_PATH + "/ready")
@app.get(VERSION_PATH + "/ready")
async def model_ready():
    return {"name": NAME, "ready": True}


@app.get(MODEL_PATH)
@app.get(VERSION_PATH)
async def model_metadata():
    return {
        "name": NAME,
        "versions": [VERSION],
        "platform": "onnx_onnxv1",
        "inputs": [INPUT],
        "outputs": [OUTPUT],
    }


def check_parameters(obj: dict):
    params = obj.get("parameters", {})
    if not isinstance(params, dict):
        raise HTTPException(400, "parameters must be an object")
    for value in params.values():
        if not isinstance(value, (str, bool, int, float)):
            raise HTTPException(400, "Invalid parameter value")
        if isinstance(value, float) and not math.isfinite(value):
            raise HTTPException(400, "Invalid numeric parameter")


def get_tensor(items, name: str) -> dict:
    if not isinstance(items, list) or len(items) != 1:
        raise HTTPException(400, f"Expected one tensor named {name}")
    tensor = items[0]
    if not isinstance(tensor, dict) or tensor.get("name") != name:
        raise HTTPException(400, f"Expected tensor named {name}")
    check_parameters(tensor)
    return tensor


def parse_input(body) -> list:
    if not isinstance(body, dict) or not isinstance(body.get("id", ""), str):
        raise HTTPException(400, "Expected an object with an optional string id")
    check_parameters(body)
    if "outputs" in body:
        get_tensor(body["outputs"], OUTPUT["name"])

    tensor = get_tensor(body.get("inputs"), INPUT["name"])
    shape = tensor.get("shape")
    if shape != INPUT["shape"] or any(type(n) is not int for n in shape):
        raise HTTPException(400, "Expected shape [1, 4]")
    if tensor.get("datatype") != INPUT["datatype"]:
        raise HTTPException(400, "Expected datatype FP32")

    data = tensor.get("data")
    if isinstance(data, list) and len(data) == 1:
        data = data[0]
    if not isinstance(data, list) or len(data) != 4:
        raise HTTPException(400, "Expected four input values")
    for value in data:
        if type(value) not in (int, float) or not -3.4028235e38 <= value <= 3.4028235e38:
            raise HTTPException(400, "Expected finite FP32 numbers")
    return data


@app.post(MODEL_PATH + "/infer")
@app.post(VERSION_PATH + "/infer")
async def infer(request: Request):
    try:
        body = json.loads(await request.body())
        if isinstance(body, dict) and isinstance(body.get("id"), str):
            body["id"].encode("utf-8")
    except (ValueError, RecursionError):
        raise HTTPException(400, "Invalid JSON or request id") from None

    values = parse_input(body)
    result = {
        "model_name": NAME,
        "model_version": VERSION,
        "outputs": [{**OUTPUT, "data": predict(values)}],
    }
    if "id" in body:
        result["id"] = body["id"]
    return result
